"""Audit point recovery and between-source differences under identical support."""
import numpy as np


def paired_errors(prediction, target, held):
    """Return seven [pair, channel] arrays for a fixed common-mask comparison.

    Values have axes (pair, source, window, channel) with exactly two sources.
    Both sources must have exactly the same held positions. At least one
    position must be held per pair. The caller must separately ensure both
    sources also have identical visible masks and no target enters the encoder.
    Pool the squared errors before division, e.g. 1 - mean(delta_error) /
    mean(delta_power). A zero denominator gives no defined score.
    """
    x, y, m = map(np.asarray, (prediction, target, held))
    if (x.ndim != 4 or not all(x.shape) or x.shape[1] != 2 or y.shape != x.shape
            or x.dtype.kind != "f" or y.dtype.kind != "f"
            or m.dtype != np.bool_ or m.shape != x.shape[:-1]):
        raise ValueError("expected float [N,2,W,C] and boolean [N,2,W]")
    if not np.array_equal(m[:, 0], m[:, 1]) or not m[:, 0].any(1).all():
        raise ValueError("expected a common nonempty target mask per pair")

    def select(values):
        values = np.where(m[..., None], values, 0).astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite value at a held position")
        return values

    x, y = select(x), select(y)
    count = m[:, 0].sum(axis=1)[:, None]
    dx, dy = x[:, 0] - x[:, 1], y[:, 0] - y[:, 1]

    def mse(values):
        return np.square(values).sum(axis=-2) / count

    def center(delta):
        offset = delta.sum(axis=1) / count
        return np.where(m[:, 0, :, None], delta - offset[:, None, :], 0)

    def point(values):
        return mse(values[:, 0]) / 2 + mse(values[:, 1]) / 2

    return {
        "zero": point(y),
        "real": point(y - x),
        "swap": point(y - x[:, ::-1]),
        "delta_power": mse(dy),
        "delta_error": mse(dy - dx),
        "centered_power": mse(center(dy)),
        "centered_error": mse(center(dy) - center(dx)),
    }
