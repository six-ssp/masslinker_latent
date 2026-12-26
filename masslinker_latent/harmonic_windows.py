"""Analytic Fourier features of Gaussian curves on the normalized retention-time axis."""
import numpy as np
from scipy.stats import rankdata


HARMONICS = np.array([1, 2, 4, 8, 16], dtype=np.float64)


def harmonic_windows(rbf, observed):
    """Return per-window amplitude/shape features and a phase-sensitive control."""
    x = np.asarray(rbf, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    if x.shape != (1828, 60) or observed.shape != (1828,) or not np.isfinite(x).all():
        raise ValueError("Expected one finite 1828-window W/C/B encoding and its observed mask")
    invariant = np.zeros((1828, 8), dtype=np.float32)
    phase = np.zeros_like(invariant)
    if not observed.any():
        return invariant, phase
    weights, center, width = np.split(x[observed], 3, axis=1)
    if (width < 0).any() or np.any((weights != 0) & (width == 0)):
        raise ValueError("Invalid Gaussian width")
    coefficient = weights * width
    bound = np.abs(coefficient).sum(1)
    if (bound == 0).any():
        raise ValueError("Marked observed but has no nonzero Gaussian coefficient")
    omega = 2 * np.pi * HARMONICS / 1800.
    spectrum = np.einsum("wk,wkh->wh", coefficient,
                         np.exp(-.5 * (width[:, :, None] * omega) ** 2 - 1j * center[:, :, None] * omega))
    signed_area = coefficient.sum(1)
    # Ranking each specimen separately removes a common positive amplitude gain.
    invariant[observed, 0] = 1
    invariant[observed, 1] = (rankdata(np.abs(signed_area)) - .5) / len(bound)
    invariant[observed, 2] = signed_area / bound
    invariant[observed, 3:] = np.abs(spectrum) / bound[:, None]
    phase[observed, :3] = invariant[observed, :3]
    phase[observed, 3:] = spectrum.real / bound[:, None]
    return invariant, phase
