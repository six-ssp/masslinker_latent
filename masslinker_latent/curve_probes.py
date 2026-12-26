"""A candidate basis-invariant description retaining normalized curve position/shape.

Each feature is the integral of the fitted curve against a unit-area Gaussian
probe. The probe positions use the encoder's file-normalized coordinate axis,
not physical seconds. These are smoothed signal features, not concentrations.
Finite probes are not an invertible representation of arbitrary curves; unlike
whole-line area/RMS they deliberately retain sensitivity to coordinate shifts.
This module does not change any existing preprocessing or training pipeline.
"""
import numpy as np
from .curve_summaries import curve_features


def gaussian_probes(rbf, *, components=20, centers=None, probe_width=1800. / 64,
                    batch_windows=128):
    """Compute <f, Normal(center, probe_width**2)> analytically.

For f(t)=sum W exp(-(t-C)**2/(2 B**2)), each response equals
sum W B/sqrt(B**2+s**2) exp(-(C-center)**2/(2*(B**2+s**2))).
Default probes are 64 fixed bin midpoints on [0,1800]; no data are used to fit
their positions or width. Returned values are float64, before signed-log scaling.
"""
    if type(components) is not int or components < 1 or type(batch_windows) is not int or batch_windows < 1:
        raise ValueError('Positive integer component and chunk counts required')
    if not np.isfinite(probe_width) or probe_width <= 0:
        raise ValueError('Positive finite probe width required')
    positions = (np.arange(64, dtype=np.float64) + .5) * (1800. / 64) if centers is None else np.asarray(centers, np.float64)
    if positions.ndim != 1 or not len(positions) or not np.isfinite(positions).all():
        raise ValueError('A nonempty finite vector of probe centers is required')
    x = np.asarray(rbf, np.float64)
    if x.ndim < 2 or x.shape[-1] != 3 * components or not np.isfinite(x).all():
        raise ValueError('Finite RBF array with W/C/B blocks required')
    flat = x.reshape(-1, 3 * components)
    result = np.empty((len(flat), len(positions)), np.float64)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        for start in range(0, len(flat), batch_windows):
            w, c, b = np.split(flat[start:start + batch_windows], 3, axis=1)
            if (b < 0).any() or ((w != 0) & (b == 0)).any():
                raise ValueError('Nonnegative widths; every active kernel must have positive width')
            width = np.hypot(b, probe_width)
            distance = (c[..., None] - positions) / width[..., None]
            result[start:start + len(w)] = np.sum(
                (w * (b / width))[..., None] * np.exp(-.5 * distance**2), axis=1)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite Gaussian probe response')
    return result.reshape(*x.shape[:-1], len(positions))


def curve_probe_features(rbf, *, components=20, centers=None, probe_width=1800. / 64,
                         batch_windows=128):
    """Keep the two existing summaries and append signed-log probe responses.

Default output has 66 features per window. Any statistical normalization must
subsequently be fitted on training data only, as in the existing pipeline.
"""
    summary, info = curve_features(rbf, components=components, batch_windows=batch_windows)
    probes = gaussian_probes(rbf, components=components, centers=centers,
                             probe_width=probe_width, batch_windows=batch_windows)
    transformed = np.sign(probes) * np.log1p(np.abs(probes))
    return np.concatenate((summary, transformed), axis=-1), dict(info,
        probe_count=probes.shape[-1], probe_width=float(probe_width),
        coordinate='encoder file-normalized axis; not physical seconds',
        probe_domain='whole real line', translation_invariant=False)
