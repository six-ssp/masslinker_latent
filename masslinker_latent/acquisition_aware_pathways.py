"""Experimental pathway pooling with reviewed acquisition evidence.

This module is not wired into existing training. A zero RBF weight is not an
observability mask. Only independently reviewed acquisition fields are accepted.
State codes describe recorded signals, not metabolite identity or concentration.
"""
from enum import IntEnum
import numpy as np


class SignalState(IntEnum):
    RETAINED = 0
    BELOW_ENCODER_THRESHOLD = 1
    CONFIRMED_UNMEASURED = 2
    COVERED_NO_POSITIVE_SIGNAL = 3
    UNKNOWN_NO_POSITIVE_SIGNAL = 4
    ARTIFICIALLY_HIDDEN = 5


def classify_signals(confirmed_structural_missing, acquisition_status_known,
                     positive_counts, threshold_counts):
    missing, known = np.asarray(confirmed_structural_missing), np.asarray(acquisition_status_known)
    positive, retained = np.asarray(positive_counts), np.asarray(threshold_counts)
    if missing.ndim != 1 or any(x.shape != missing.shape for x in (known, positive, retained)):
        raise ValueError('One aligned vector per independent signal required')
    if missing.dtype != bool or known.dtype != bool:
        raise ValueError('Reviewed Boolean acquisition masks required')
    if any(not np.issubdtype(x.dtype, np.integer) or (x < 0).any() for x in (positive, retained)):
        raise ValueError('Nonnegative integer point counts required')
    if (retained > positive).any() or (missing & (~known | (positive > 0))).any():
        raise ValueError('Conflicting acquisition evidence')
    state = np.full(missing.shape, SignalState.UNKNOWN_NO_POSITIVE_SIGNAL, np.int8)
    state[known] = SignalState.COVERED_NO_POSITIVE_SIGNAL
    state[missing] = SignalState.CONFIRMED_UNMEASURED
    state[positive > 0] = SignalState.BELOW_ENCODER_THRESHOLD
    state[retained > 0] = SignalState.RETAINED
    return state


def _membership(counts, signals):
    if counts.format != 'csr' or counts.shape[1] != signals or not counts.has_canonical_format:
        raise ValueError('Canonical CSR membership of independent signals required')
    sizes = np.asarray(counts.sum(1)).ravel()
    if not np.all(counts.data == 1) or (sizes <= 0).any():
        raise ValueError('Unique binary membership and nonempty pathways required')
    return sizes


def _pool(features, counts, eligible):
    n = np.asarray(counts @ eligible.astype(np.float64)).ravel()
    if not np.isfinite(features[eligible]).all():
        raise ValueError('Eligible encoded descriptors must be finite')
    pooled = counts @ np.where(eligible[:, None], features, 0)
    pooled /= np.maximum(n, 1)[:, None]
    return pooled.astype(np.float32), n.astype(np.int64)


def pool_acquisition_view(features, counts, states, visible, *, policy):
    """Return separate model inputs and reconstruction targets.

    exclude_confirmed_unmeasured changes only reviewed structural absence;
    other encoded zeros remain, explicitly without declaring biological absence.
    retained_only is a separate sensitivity analysis: it excludes censored and
    unknown targets too, but selects on detection and can introduce selection bias.
    Never select between these policies using held-out disease labels.
    Target metadata must not be passed to the encoder. Input state fractions hide
    signal-dependent state under the SAME corruption mask in every pathway alias.
    """
    x = np.asarray(features, np.float64); states = np.asarray(states); visible = np.asarray(visible)
    if x.ndim != 2 or states.shape != x.shape[:1] or visible.shape != states.shape or visible.dtype != bool:
        raise ValueError('Aligned features, states and Boolean source visibility required')
    if not np.isin(states, list(range(5))).all():
        raise ValueError('Only pre-corruption acquisition states allowed')
    sizes = _membership(counts, len(x))
    if policy == 'exclude_confirmed_unmeasured':
        eligible = states != SignalState.CONFIRMED_UNMEASURED
    elif policy == 'retained_only':
        eligible = states == SignalState.RETAINED
    else:
        raise ValueError('Explicit acquisition policy required')
    target, target_n = _pool(x, counts, eligible)
    inputs, input_n = _pool(x, counts, eligible & visible)
    input_states = states.copy(); input_states[~visible] = SignalState.ARTIFICIALLY_HIDDEN
    fractions = np.stack([np.asarray(counts @ (input_states == s).astype(float)).ravel()/sizes
                          for s in SignalState], axis=-1).astype(np.float32)
    return dict(inputs=inputs, input_coverage=(input_n/sizes).astype(np.float32),
                input_state_fractions=fractions, target=target,
                target_valid=target_n > 0, target_member_count=target_n)


def masked_pathway_mse(prediction, target, valid, sample_weights=None):
    """Average supported pathways within each sample, then weighted samples.

    Unsupported entries contribute neither error nor gradient. An empty batch is
    an error, not evidence of perfect reconstruction. Masks must come from clean
    acquisition support, independently of artificial input corruption.
    """
    import torch
    if prediction.ndim != 3 or prediction.shape != target.shape or valid.shape != prediction.shape[:2] or valid.dtype != torch.bool:
        raise ValueError('B x P x D predictions with a Boolean B x P target mask required')
    support = valid.any(1)
    if not bool(support.any()):
        raise ValueError('No supported reconstruction targets in batch')
    weights = torch.ones(len(valid), device=prediction.device) if sample_weights is None else sample_weights
    if weights.shape != support.shape or not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()) or not bool(weights[support].sum() > 0):
        raise ValueError('Finite nonnegative sample weights with positive supported mass required')
    losses = []
    for i in torch.where(support)[0]:
        p, t = prediction[i][valid[i]], target[i][valid[i]]
        if not bool(torch.isfinite(p).all() & torch.isfinite(t).all()):
            raise ValueError('Supported predictions and targets must be finite')
        losses.append((p.float()-t.float()).square().mean())
    return (torch.stack(losses)*weights[support]).sum()/weights[support].sum()
