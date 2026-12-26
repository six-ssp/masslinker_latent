"""Experimental, gap-guarded profile intensity averages in explicit ion windows.

This does not assign metabolites, choose mass tolerances, subtract blanks, or
turn a bracketed interval into proof of biological absence. For centroid data,
the existing strict-window point sum is retained. Profile means have intensity
units; they are not the legacy sum and need separate calibration/versioning.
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
    means=np.zeros(len(bounds));supported=np.zeros(len(bounds),bool);reasons=[]
    gaps=np.diff(mz)
    for k,(lo,hi) in enumerate(bounds):
        if lo<mz[0] or hi>mz[-1]:reasons.append('unbracketed');continue
        left=max(0,int(np.searchsorted(mz,lo,side='right'))-1)
        right=min(len(mz)-1,int(np.searchsorted(mz,hi,side='left')))
        crossed=gaps[left:right]
        local=gaps[max(0,left-context):min(len(gaps),right+context)]
        typical=float(np.median(local))
        if not len(crossed) or (crossed>max_gap_mz).any() or (crossed>max_gap_ratio*typical).any():
            reasons.append('gap_guard');continue
        # Integrate only intersecting segments: no cancellation of a large
        # cumulative integral and no extrapolation across unrecorded regions.
        a=np.maximum(mz[left:right],lo);b=np.minimum(mz[left+1:right+1],hi)
        slope=(y[left+1:right+1]-y[left:right])/crossed
        ya=y[left:right]+slope*(a-mz[left:right]);yb=y[left:right]+slope*(b-mz[left:right])
        means[k]=np.sum(.5*(ya+yb)*(b-a),dtype=np.float64)/(hi-lo)
        supported[k]=True;reasons.append('bracketed_profile')
    if not np.isfinite(means).all() or (means<0).any():raise FloatingPointError('Invalid profile integration')
    return means,supported,reasons


def centroid_window_sums(mz, intensity, bounds, *, threshold=1000.):
    mz=np.asarray(mz,dtype=np.float64);y=np.asarray(intensity,dtype=np.float64);bounds=np.asarray(bounds,dtype=np.float64)
    if mz.ndim!=1 or mz.shape!=y.shape or not np.isfinite(mz).all() or not np.isfinite(y).all() or (y<0).any() or (np.diff(mz)<0).any():
        raise ValueError('Sorted finite aligned centroid arrays required')
    if bounds.ndim!=2 or bounds.shape[1]!=2 or not np.isfinite(bounds).all() or (bounds[:,0]>=bounds[:,1]).any() or not np.isfinite(threshold) or threshold<0:
        raise ValueError('Valid bounds and threshold required')
    left=np.searchsorted(mz,bounds[:,0],side='right');right=np.searchsorted(mz,bounds[:,1],side='left')
    return np.array([y[a:b][y[a:b]>threshold].sum(dtype=np.float64) for a,b in zip(left,right)])
