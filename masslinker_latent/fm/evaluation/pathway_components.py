"""Decompose a cross-polarity match without fitting a projection or reading labels."""
import numpy as np

from .pair_match import match_differences


def pathway_components(states):
    """Summarize [pair, A+/B+/A-/B-, pathway, channel] differences.

    The constant component repeats each spectrum's channel means across all
    named pathways. Its orthogonal complement keeps the pathway deviations.
    Report separate assignment credit, plus contributions to the *original*
    cosine using its original denominator (not the component norms).
    """
    x = np.asarray(states)
    if x.ndim != 4 or x.shape[1:3] != (4, 256) or not x.size or x.dtype.kind != "f":
        raise ValueError("expected floating [pairs, 4, 256, width] states")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite states")
    with np.errstate(over="raise", invalid="raise"):
        mean = x.mean(axis=2, keepdims=True)
        shared = np.broadcast_to(mean, x.shape)
        local = x - shared

        def differences(z):
            return (z[:, ::2] - z[:, 1::2]).reshape(len(z), 2, -1)

        def norm2(z):
            return np.einsum("ijk,ijk->ij", z, z)

        power = norm2(differences(x))
        denominator = np.sqrt(power[:, 0]) * np.sqrt(power[:, 1])
        result = {}
        for name, z in (("full", x), ("shared", shared), ("residual", local)):
            cos, score = match_differences(*z.transpose(1, 0, 2, 3))
            result[name + "_cosine"] = cos
            result[name + "_accuracy"] = score
            diff = differences(z)
            dot = np.einsum("ij,ij->i", diff[:, 0], diff[:, 1])
            result[name + "_term"] = dot / np.where(denominator > 0, denominator, 1.)
            if name == "shared":
                ratio = norm2(diff) / np.where(power > 0, power, 1.)
                result["positive_share"], result["negative_share"] = ratio.T
        return result
