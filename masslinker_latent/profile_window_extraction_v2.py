"""Vectorized equivalent of the v1 gap-guarded profile-window integral.

Window support, gap policy, units and threshold semantics are unchanged.
Group narrow intervals by the number of intersected segments; bound temporary
matrix size and use a scalar fallback for windows spanning more than 64 segments.
"""
import numpy as np


def profile_window_means(mz, intensity, bounds, *, max_gap_mz, max_gap_ratio=4., context=8):
    mz=np.asarray(mz,dtype=np.float64);y=np.asarray(intensity,dtype=np.float64)
    bounds=np.asarray(bounds,dtype=np.float64)
    if mz.ndim!=1 or y.shape!=mz.shape or len(mz)<2 or not np.isfinite(mz).all() or not np.isfinite(y).all() or (y<0).any() or (np.diff(mz)<=0).any():
        raise ValueError('At least two strictly increasing finite profile coordinates and nonnegative intensities required')
    if bounds.ndim!=2 or bounds.shape[1]!=2 or not np.isfinite(bounds).all() or (bounds[:,0]>=bounds[:,1]).any():
        raise ValueError('Finite increasing bounds required')
    if not np.isfinite([max_gap_mz,max_gap_ratio]).all() or max_gap_mz<=0 or max_gap_ratio<1 or context<1:
        raise ValueError('Explicit finite positive gap limits required')
    means=np.zeros(len(bounds));supported=np.zeros(len(bounds),bool)
    reasons=np.full(len(bounds),'unbracketed',dtype=object)
    gaps=np.diff(mz)
    valid=(bounds[:,0]>=mz[0])&(bounds[:,1]<=mz[-1])
    left=np.maximum(0,np.searchsorted(mz,bounds[:,0],side='right')-1)
    right=np.minimum(len(mz)-1,np.searchsorted(mz,bounds[:,1],side='left'))
    count=right-left
    reasons[valid]='gap_guard'
    for n in np.unique(count[valid]):
        rows=np.flatnonzero(valid&(count==n))
        if n<=0:continue
        if n>64:
            for k in rows:
                lo,hi=bounds[k];a0,b0=left[k],right[k]
                crossed=gaps[a0:b0];local=gaps[max(0,a0-context):min(len(gaps),b0+context)]
                if (crossed>max_gap_mz).any() or (crossed>max_gap_ratio*float(np.median(local))).any():continue
                a=np.maximum(mz[a0:b0],lo);b=np.minimum(mz[a0+1:b0+1],hi)
                slope=(y[a0+1:b0+1]-y[a0:b0])/crossed
                ya=y[a0:b0]+slope*(a-mz[a0:b0]);yb=y[a0:b0]+slope*(b-mz[a0:b0])
                means[k]=np.sum(.5*(ya+yb)*(b-a),dtype=np.float64)/(hi-lo)
                supported[k]=True;reasons[k]='bracketed_profile'
            continue
        # Bound memory even when a caller provides substantially more windows.
        for start in range(0,len(rows),4096):
            subset=rows[start:start+4096]
            local_index=left[subset,None]+np.arange(-context,n+context)[None,:]
            local_valid=(local_index>=0)&(local_index<len(gaps))
            local=np.where(local_valid,gaps[np.clip(local_index,0,len(gaps)-1)],np.nan)
            typical=np.nanmedian(local,axis=1)
            indices=left[subset,None]+np.arange(n)[None,:]
            crossed=gaps[indices]
            keep=~((crossed>max_gap_mz)|(crossed>max_gap_ratio*typical[:,None])).any(axis=1)
            selected=subset[keep];indices=indices[keep];crossed=crossed[keep]
            lo=bounds[selected,0,None];hi=bounds[selected,1,None]
            a=np.maximum(mz[indices],lo);b=np.minimum(mz[indices+1],hi)
            slope=(y[indices+1]-y[indices])/crossed
            ya=y[indices]+slope*(a-mz[indices]);yb=y[indices]+slope*(b-mz[indices])
            means[selected]=np.sum(.5*(ya+yb)*(b-a),axis=1,dtype=np.float64)/(hi[:,0]-lo[:,0])
            supported[selected]=True;reasons[selected]='bracketed_profile'
    if not np.isfinite(means).all() or (means<0).any():raise FloatingPointError('Invalid profile integration')
    return means,supported,reasons.tolist()


def centroid_window_sums(mz, intensity, bounds, *, threshold=1000.):
    mz=np.asarray(mz,dtype=np.float64);y=np.asarray(intensity,dtype=np.float64);bounds=np.asarray(bounds,dtype=np.float64)
    if mz.ndim!=1 or mz.shape!=y.shape or not np.isfinite(mz).all() or not np.isfinite(y).all() or (y<0).any() or (np.diff(mz)<0).any():
        raise ValueError('Sorted finite aligned centroid arrays required')
    if bounds.ndim!=2 or bounds.shape[1]!=2 or not np.isfinite(bounds).all() or (bounds[:,0]>=bounds[:,1]).any() or not np.isfinite(threshold) or threshold<0:
        raise ValueError('Valid bounds and threshold required')
    left=np.searchsorted(mz,bounds[:,0],side='right');right=np.searchsorted(mz,bounds[:,1],side='left')
    return np.array([y[a:b][y[a:b]>threshold].sum(dtype=np.float64) for a,b in zip(left,right)])
