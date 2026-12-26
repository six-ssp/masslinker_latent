"""Per-acquisition curve coordinates invariant to positive global signal gain.

A single scale is the median of positive RMS values across windows. The same
scale divides signed mean-area and RMS before log1p. No cohort statistics,
labels, learned parameters or separate area/RMS scaling are used. Removing
absolute intensity can also remove biology; downstream controls are required.
"""
import numpy as np


def relative_curve_features(log_curves):
    x=np.asarray(log_curves,dtype=np.float64)
    if x.ndim<2 or x.shape[-1]!=2 or x.shape[-2]<1 or not np.isfinite(x).all():
        raise ValueError('Finite window-by-two log curve coordinates required')
    if (x[...,1]<0).any():
        raise ValueError('Log RMS must be nonnegative')
    with np.errstate(over='raise',invalid='raise'):
        area=np.sign(x[...,0])*np.expm1(np.abs(x[...,0]))
        rms=np.expm1(x[...,1])
    flat_rms=rms.reshape(-1,rms.shape[-1])
    active=flat_rms>0
    if ((rms==0)&(area!=0)).any():
        raise ValueError('Nonzero area cannot accompany exactly zero curve energy')
    scales=np.array([np.median(v[v>0]) if np.any(v>0) else 1. for v in flat_rms])
    if not np.isfinite(scales).all() or (scales<=0).any():
        raise ValueError('Finite positive per-acquisition scale required')
    scales=scales.reshape(rms.shape[:-1])
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        normalized_area=area/scales[...,None]
        normalized_rms=rms/scales[...,None]
        output=np.stack([np.sign(normalized_area)*np.log1p(np.abs(normalized_area)),np.log1p(normalized_rms)],axis=-1)
    if not np.isfinite(output).all():
        raise FloatingPointError('Nonfinite relative curve coordinates')
    return output,dict(scale=scales,active_windows=active.sum(1).reshape(rms.shape[:-1]),
        rule='One median-positive-RMS scale per acquisition shared by both curve channels')
