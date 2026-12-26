"""Basis-invariant summaries of the fitted Gaussian curve, not concentrations.

The audited encoder uses f(t)=sum_i W_i exp(-(t-C_i)^2/(2 B_i^2)).
Whole-real-line integrals include fitted tails outside the measured scan range.
Division by 1800 uses the encoder's normalized coordinate scale, not physical
seconds. A zero summary is not evidence of biological metabolite absence.
"""
import numpy as np


def curve_summaries(rbf, components=20, normalization_time=1800., batch_windows=256):
    """Return (..., 2) signed mean-area and RMS, plus roundoff diagnostics.

Integrating f gives sqrt(2*pi)*sum(W*B). Integrating f*f gives a quadratic
form in the analytic Gaussian Gram matrix. Inactive zero-width kernels are
allowed only with zero weight, matching empty-window encoder outputs.
"""
    if type(components) is not int or components < 1 or type(batch_windows) is not int or batch_windows < 1:
        raise ValueError('Positive integer component and chunk counts required')
    if not np.isfinite(normalization_time) or normalization_time <= 0:
        raise ValueError('Positive finite coordinate normalization required')
    x = np.asarray(rbf, dtype=np.float64)
    if x.ndim < 2 or x.shape[-1] != 3*components or not np.isfinite(x).all():
        raise ValueError('Finite RBF arrays with W/C/B blocks required')
    shape = x.shape[:-1]
    flat = x.reshape(-1, 3*components)
    out = np.empty((len(flat), 2), np.float64)
    clipped = 0
    minimum = float('inf')
    for start in range(0, len(flat), batch_windows):
        w, c, b = np.split(flat[start:start+batch_windows], 3, axis=1)
        if (b < 0).any() or ((w != 0) & (b == 0)).any():
            raise ValueError('Nonnegative widths and positive width for every active kernel required')
        # Width-one placeholders contribute exactly zero because their W is zero.
        safe = np.where(b > 0, b, 1.)
        variance_sum = safe[:, :, None]**2 + safe[:, None, :]**2
        center_difference = c[:, :, None]-c[:, None, :]
        gram = (np.sqrt(2*np.pi)*safe[:, :, None]*safe[:, None, :]/np.sqrt(variance_sum)
                * np.exp(-center_difference**2/(2*variance_sum)))
        energy = np.einsum('bi,bij,bj->b', w, gram, w, optimize=True)
        absolute_bound = np.einsum('bi,bij,bj->b', np.abs(w), gram, np.abs(w), optimize=True)
        tolerance = 256*np.finfo(np.float64).eps*absolute_bound
        if (energy < -tolerance).any():
            raise FloatingPointError('Gaussian energy is negative beyond roundoff allowance')
        minimum = min(minimum, float(energy.min(initial=float('inf'))))
        clipped += int((energy < 0).sum())
        area = np.sqrt(2*np.pi)*np.sum(w*b, axis=1)/normalization_time
        rms = np.sqrt(np.maximum(energy, 0)/normalization_time)
        out[start:start+len(w)] = np.column_stack([area, rms])
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite curve summary')
    return out.reshape(*shape, 2), dict(windows=len(flat), negative_energy_roundoff_clipped=clipped,
        minimum_unclipped_energy=None if not len(flat) else minimum,
        normalization_time=float(normalization_time), integration_domain='whole real line')


def curve_features(rbf, **kwargs):
    summaries, diagnostics = curve_summaries(rbf, **kwargs)
    features = np.empty_like(summaries)
    features[..., 0] = np.sign(summaries[..., 0])*np.log1p(np.abs(summaries[..., 0]))
    features[..., 1] = np.log1p(summaries[..., 1])
    return features, diagnostics
