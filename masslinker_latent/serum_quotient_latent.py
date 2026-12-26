"""Train-only dilution reference and supervised low-rank MassLinker coordinates."""
import numpy as np
from scipy.linalg import eigh


def quotient_view(curves, source):
    """Probabilistic quotient of observed window RMS relative to a fitting reference."""
    intensity = np.asarray(curves[...,1], dtype=np.float64)
    if not np.isfinite(curves).all() or (intensity < 0).any():
        raise ValueError("Invalid MassLinker curve descriptors")
    seen = intensity > 0
    # The archived features are log1p(RMS); quotient estimates use log(RMS).
    log_signal = np.zeros_like(intensity)
    log_signal[seen] = np.log(np.expm1(intensity[seen]))
    prevalent = np.flatnonzero(seen[source].mean(0) >= 0.5)
    ref = np.zeros(intensity.shape[1])
    dispersion = np.zeros(len(prevalent))
    for i,w in enumerate(prevalent):
        fit = log_signal[source, w][seen[source,w]]
        ref[w] = np.median(fit)
        dispersion[i] = np.median(abs(fit - ref[w]))
    anchors = prevalent[np.argsort(dispersion,kind="stable")[:max(8, (len(prevalent)+1)//2)]]
    gain = np.zeros(len(curves))
    for i in range(len(curves)):
        active = anchors[seen[i,anchors]]
        if len(active) >= 3:
            gain[i] = np.median(log_signal[i,active] - ref[active])
    factor = np.exp(np.clip(-gain,-6,6))
    area = curves[...,0].astype(np.float64)
    relative_area = np.sign(area) * np.log1p(np.expm1(abs(area)) * factor[:,None])
    relative_rms = np.log1p(np.expm1(intensity) * factor[:,None])
    return np.stack([relative_area, relative_rms, seen],axis=-1).astype("float32"), anchors


def _scores(values, yfit, train, test, components):
    """PLS1 after fit-only scaling, via the exact small sample Gram representation."""
    n = len(train)
    x = values[train].astype(np.float64)
    mean = x.mean(0)
    scale = np.maximum(x.std(0),0.20)
    a = ((x-mean)/scale).clip(-8,8)
    b = ((values[test]-mean)/scale).clip(-8,8)
    # Recenter after clipping. All fitting statistics come from labelled sources.
    center = a.mean(0)
    a -= center
    b -= center
    g = a @ a.T
    q = b @ a.T
    v,u = eigh(g,subset_by_index=(0,n-1))
    keep = v > max(v[-1]*1e-10,1e-9)
    if not keep.any():
        return np.zeros((n,1)),np.zeros((len(test),1))
    u,s = u[:,keep],np.sqrt(v[keep])
    fit_coords = u*s
    held_coords = (q@u)/s
    y = yfit.astype(float) - yfit.mean()
    train_scores,test_scores = [],[]
    for _ in range(min(components,keep.sum())):
        axis = fit_coords.T @ y
        norm = np.linalg.norm(axis)
        if norm < 1e-7:
            break
        axis /= norm
        t,tnew = fit_coords@axis,held_coords@axis
        length = t@t
        if length < 1e-8:
            break
        load = t@fit_coords/length
        y -= t * (t@y/length)
        fit_coords -= t[:,None]*load
        held_coords -= tnew[:,None]*load
        train_scores.append(t)
        test_scores.append(tnew)
    if not train_scores:
        return np.zeros((n,1)),np.zeros((len(test),1))
    return np.column_stack(train_scores),np.column_stack(test_scores)


def quotient_embedding(curves, y, train, test, members):
    if set(train)&set(test) or set(y[train]) != {0,1}:
        raise ValueError("Binary disjoint source and target samples are required")
    adjusted, anchors = quotient_view(curves,train)
    # Two per-pathway summaries distinguish detected fraction and observed amplitude.
    # Preserve member-level information in the parallel projection of individual windows.
    parts = []
    for path in members:
        indices = np.unique(path)
        values = adjusted[:,indices,:]
        count = values[:,:,2].sum(1).clip(1)
        parts.extend((values[:,:,0].sum(1)/count,values[:,:,1].sum(1)/count,
                      values[:,:,2].mean(1)))
    paths = np.stack(parts,axis=1)
    whole = adjusted.reshape(len(adjusted),-1)
    global_scores = _scores(whole,y[train],train,test,16)
    local_scores = _scores(paths,y[train],train,test,16)
    encodings={}
    for size in (1,2,4,8,16):
        a = np.column_stack([global_scores[0][:,:size],local_scores[0][:,:size]])
        b = np.column_stack([global_scores[1][:,:size],local_scores[1][:,:size]])
        encodings[size] = a,b
    return whole, encodings, anchors
