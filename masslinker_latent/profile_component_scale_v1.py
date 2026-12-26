"""Train-only, zero-preserving candidate scaling for log-profile components.

No centering, clipping, imputation of observed values, or per-window thresholds.
The caller owns the subject split; a fitted object must never be refit on validation.
"""
import numpy as np
from .profile_components_v1 import CHANNELS, INTENSITY_CHANNELS


def _arrays(values, known):
    x = np.asarray(values)
    k = np.asarray(known)
    if x.ndim < 2 or x.shape[-1] != 32 or k.shape != x.shape or k.dtype != bool:
        raise ValueError('Aligned values and Boolean per-component masks required')
    if not np.issubdtype(x.dtype, np.floating):
        raise ValueError('Floating input required')
    if not np.isfinite(x[k]).all() or (x[k] < 0).any():
        raise ValueError('Known log-profile components must be finite and nonnegative')
    fractions = [i for i in range(32) if i not in INTENSITY_CHANNELS]
    if ((x[..., fractions] > 1) & k[..., fractions]).any():
        raise ValueError('Known fractions must lie in [0,1]')
    return x, k


def fit_component_scale(values, known):
    """Fit one RMS per intensity channel, shared across all windows.

    Only channels with RMS > 1 are downscaled; empty/zero channels retain scale 1.
    Fractions retain their physical [0,1] units. This is a candidate preconditioner,
    not batch correction or a solution to signal-dependent observation.
    """
    x, k = _arrays(values, known)
    flat = x.reshape(-1, 32).astype(np.float64)
    mask = k.reshape(-1, 32)
    counts = mask.sum(0)
    clean = np.where(mask, flat, 0.)
    peak = clean.max(0) if len(clean) else np.zeros(32)
    relative = np.divide(clean, peak, out=np.zeros_like(clean), where=peak > 0)
    rms = peak * np.sqrt(np.square(relative).sum(0) / np.maximum(counts, 1))
    scale = np.ones(32)
    scale[INTENSITY_CHANNELS] = np.maximum(1., rms[INTENSITY_CHANNELS])
    if not np.isfinite(scale).all():
        raise FloatingPointError('Nonfinite fitted scale')
    return dict(format='profile_component_scale_v1', channels=CHANNELS,
                scale=scale.tolist(), observed_counts=counts.tolist(), observed_rms=rms.tolist(),
                fit_entries=int(len(clean)), centering=False, fraction_scaling=False,
                rule='intensity scale=max(1,training-observed RMS); fractions scale=1',
                caveat='Caller must bind training-only subject provenance; no validation fitting or batch correction.')


def apply_component_scale(values, known, fitted):
    x, k = _arrays(values, known)
    if fitted.get('format') != 'profile_component_scale_v1' or fitted.get('channels') != CHANNELS:
        raise ValueError('Wrong component scaling contract')
    scale = np.asarray(fitted['scale'], np.float64)
    fractions = [i for i in range(32) if i not in INTENSITY_CHANNELS]
    if scale.shape != (32,) or not np.isfinite(scale).all() or (scale < 1).any() or (scale[fractions] != 1).any():
        raise ValueError('Invalid zero-preserving downscale factors')
    result64 = np.where(k, x.astype(np.float64), 0.) / scale
    with np.errstate(over='ignore', under='ignore'):
        result = result64.astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError('Scaling output cannot be represented as float32')
    if ((x > 0) & k & (result == 0)).any():
        raise FloatingPointError('Scaling would erase positive evidence; do not silently clip or discard it')
    return result, k.copy()
