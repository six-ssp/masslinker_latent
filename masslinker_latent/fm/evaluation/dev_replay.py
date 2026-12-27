"""Outcome-free development checks for the locked positive-ion lung front end.

Keep the acquisition method separate from the study identifier. Only the
historical Waters FUNCTION1 preparation uses native binary32 minutes. Supply
declared mass limits from the acquisition method only when documented.
"""
import math

import numpy as np

from .bin_pathways import PROTON_MASS


def waters_function1_seconds(value, unit):
    """Return the original Waters time rounded to 8 decimal places in seconds."""
    seconds_per_unit = {"UO:0000031": 60., "UO:0000010": 1.}
    if unit not in seconds_per_unit:
        raise ValueError("expected minutes or seconds")
    minutes = float(value) * seconds_per_unit[unit] / 60.
    if not math.isfinite(minutes) or not 0 <= minutes <= float(np.finfo(np.float32).max):
        raise ValueError("invalid scan time")
    return round(float(np.float32(minutes)) * 60., 8)


def evidence_scope(windows, valid, declared_mz=None):
    """Limit the E denominator to fully contained positive-ion windows.

    Pass neutral mass intervals and the initial validity mask. If the method
    range is unknown, preserve validity. Never infer a range from observed
    peaks or treat covered windows as detections. The P mask stays frozen.
    """
    neutral = np.asarray(windows, dtype=np.float64)
    mask = np.asarray(valid)
    if (mask.dtype != np.bool_ or mask.ndim != 1 or not mask.size
            or neutral.shape != (mask.size, 2) or not np.isfinite(neutral).all()
            or np.any(neutral[:, 0] >= neutral[:, 1])):
        raise ValueError("invalid mass windows or validity mask")
    if declared_mz is None:
        return mask.copy()
    scope = np.asarray(declared_mz, dtype=np.float64)
    if (scope.shape != (2,) or not np.isfinite(scope).all()
            or not 0 <= scope[0] < scope[1]):
        raise ValueError("invalid declared m/z range")
    mz = neutral + PROTON_MASS
    return mask & (mz[:, 0] >= scope[0]) & (mz[:, 1] <= scope[1])


def compare_development(archived, replayed):
    """Compare paired development outputs; return aggregate errors only.

    Inputs are mappings from the three protocols to (z_g, z_b, A0) vectors
    in identical development order, with identical reference draws. Check
    the locked fusion as well as sign changes arbitrarily close to zero.
    """
    protocols = ("single", "ref5", "ref10")
    if set(archived) != set(protocols) or set(replayed) != set(protocols):
        raise ValueError("expected single, ref5 and ref10")
    errors = {}
    flips = {}
    n = None
    gates = None
    for name in protocols:
        pair = np.asarray([archived[name], replayed[name]], dtype=np.float64)
        if (pair.ndim != 3 or pair.shape[:2] != (2, 3) or not pair.shape[-1]
                or not np.isfinite(pair).all()):
            raise ValueError("expected pairs of three finite score vectors")
        if n is None:
            n = pair.shape[-1]
            gates = pair[:, 0]
        if pair.shape[-1] != n or not np.array_equal(gates, pair[:, 0]):
            raise ValueError("gate or development population changed between protocols")
        if not np.allclose(pair[:, 2], .5 * (pair[:, 0] + pair[:, 1]), atol=1e-12, rtol=0):
            raise ValueError("unexpected fusion rule")
        maxima = np.abs(pair[0] - pair[1]).max(axis=1)
        errors[name] = dict(zip(("z_g", "z_b", "A0"), maxima.tolist()))
        flips[name] = int(np.count_nonzero((pair[0, 2] >= 0) != (pair[1, 2] >= 0)))
    return dict(rows=n, max_abs=errors, sign_changes=flips,
                passed=max(max(row.values()) for row in errors.values()) < 2e-5
                and not any(flips.values()))
