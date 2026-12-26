"""Moments on measured adjacent scan intervals, without filling missing time.

Provides continuous candidate inputs, not peak identification or blank removal.
Zero placeholders always carry an explicit availability flag and time coverage.
No population fitting, clinical labels, or detection threshold is used here.
"""
import numpy as np


def supported_trace_features(rt, values, support, *, max_gap_seconds=3.):
    rt=np.asarray(rt,dtype=np.float64);values=np.asarray(values,dtype=np.float64)
    support=np.asarray(support)
    if rt.ndim!=1 or len(rt)<2 or values.ndim!=2 or values.shape[0]!=len(rt) or support.shape!=values.shape or support.dtype!=bool:
        raise ValueError('Aligned time by window arrays with boolean support required')
    if not np.isfinite(rt).all() or (np.diff(rt)<=0).any() or not np.isfinite(max_gap_seconds) or max_gap_seconds<=0:
        raise ValueError('Finite ordered scan times and positive gap bound required')
    if not np.isfinite(values[support]).all() or (values[support]<0).any():
        raise ValueError('Supported intensities must be finite and nonnegative')
    dt=np.diff(rt)[:,None]
    edges=support[:-1]&support[1:]&(dt<=max_gap_seconds)
    # Discard unsupported storage before arithmetic, so NaN or extreme fill
    # values cannot contaminate a valid window or trigger numeric overflow.
    y=np.where(support,values,0.)
    a=np.where(edges,y[:-1],0.);b=np.where(edges,y[1:],0.)
    duration=np.sum(np.where(edges,dt,0.),axis=0)
    area=np.sum(.5*(a+b)*dt,axis=0)
    # Exact integral of the square of a linear interpolation on each edge.
    square_area=np.sum((a*a+a*b+b*b)*dt/3.,axis=0)
    available=duration>0
    mean=np.divide(area,duration,out=np.zeros_like(area),where=available)
    rms=np.sqrt(np.divide(square_area,duration,out=np.zeros_like(area),where=available))
    coverage=duration/(rt[-1]-rt[0])
    if not np.isfinite(mean).all() or not np.isfinite(rms).all():raise FloatingPointError('Moment overflow')
    # Preserve sample-internal signal scale; any population standardization
    # belongs in the training fold, never in this extraction function.
    feature=np.stack([np.log1p(mean),np.log1p(rms),coverage,available.astype(float)],axis=-1)
    return dict(mean=mean,rms=rms,observed_area=area,observed_square_area=square_area,
        supported_duration_seconds=duration,coverage_fraction=coverage,available=available,features=feature)
