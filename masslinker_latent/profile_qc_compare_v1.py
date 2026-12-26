"""Descriptive profile/QC comparisons on explicitly shared RT support.

No feature admission thresholds, imputation, clinical labels, or blank-based
subtraction. Undefined ratios remain NaN for the reporting layer to label.
"""
import numpy as np


def resample_supported(rt, values, support, grid, *, max_gap_seconds):
    rt=np.asarray(rt,dtype=float);values=np.asarray(values,dtype=float);support=np.asarray(support)
    grid=np.asarray(grid,dtype=float)
    if rt.ndim!=1 or len(rt)<2 or values.ndim!=2 or values.shape[0]!=len(rt) or support.shape!=values.shape or support.dtype!=bool:
        raise ValueError('Aligned scan by window arrays and boolean support required')
    if grid.ndim!=1 or not np.isfinite(grid).all() or not np.isfinite(rt).all() or (np.diff(rt)<=0).any() or (np.diff(grid)<=0).any():
        raise ValueError('Finite strictly increasing time coordinates required')
    if not np.isfinite(values[support]).all() or (values[support]<0).any() or not np.isfinite(max_gap_seconds) or max_gap_seconds<=0:
        raise ValueError('Finite nonnegative supported values and positive gap limit required')
    out=np.zeros((len(grid),values.shape[1]));valid=np.zeros_like(out,dtype=bool)
    right=np.searchsorted(rt,grid,side='left')
    for i,(t,j) in enumerate(zip(grid,right)):
        if j<len(rt) and t==rt[j]:
            valid[i]=support[j];out[i]=np.where(valid[i],values[j],0);continue
        if j==0 or j==len(rt) or rt[j]-rt[j-1]>max_gap_seconds:continue
        valid[i]=support[j-1]&support[j]
        weight=(t-rt[j-1])/(rt[j]-rt[j-1])
        out[i]=np.where(valid[i],(1-weight)*values[j-1]+weight*values[j],0)
    return out,valid


def common_integrals(grid,values,support):
    grid=np.asarray(grid,dtype=float);values=np.asarray(values,dtype=float);support=np.asarray(support)
    if grid.ndim!=1 or len(grid)<2 or values.ndim!=3 or values.shape[1]!=len(grid) or support.shape!=values.shape or support.dtype!=bool:
        raise ValueError('Expected replicate by time by window arrays')
    if not np.isfinite(grid).all() or (np.diff(grid)<=0).any() or not np.isfinite(values[support]).all() or (values[support]<0).any():
        raise ValueError('Finite ordered times and nonnegative supported values required')
    common=support.all(axis=0);edges=common[:-1]&common[1:];dt=np.diff(grid)[:,None]
    duration=(edges*dt).sum(axis=0)
    trapezoids=.5*(values[:,:-1]+values[:,1:])*dt[None,:,:]
    area=np.where(edges[None,:,:],trapezoids,0).sum(axis=1)
    average=np.divide(area,duration[None,:],out=np.full_like(area,np.nan),where=duration[None,:]>0)
    return dict(duration_seconds=duration,area=area,mean=average,common_points=common.sum(axis=0))


def blank_and_two_qc_metrics(grid,values,support):
    """Order: process blank, QCHI A, QCHI B. CV is descriptive for n=2."""
    values=np.asarray(values,dtype=float);support=np.asarray(support)
    if values.shape[0]!=3:raise ValueError('Exactly one blank and two QCHI required')
    three=common_integrals(grid,values,support)
    two=common_integrals(grid,values[1:],support[1:])
    blank,a,b=three['mean'];qc_mean=(a+b)/2
    blank_fraction=np.divide(blank,qc_mean,out=np.full_like(qc_mean,np.nan),where=qc_mean>0)
    fold=np.divide(qc_mean,blank,out=np.full_like(qc_mean,np.nan),where=blank>0)
    qa,qb=two['mean'];pair_mean=(qa+qb)/2
    cv=np.divide(np.abs(qa-qb)/np.sqrt(2),pair_mean,out=np.full_like(pair_mean,np.nan),where=pair_mean>0)
    return dict(common_blank_qc_duration_seconds=three['duration_seconds'],common_qc_duration_seconds=two['duration_seconds'],
        blank_mean=blank,qc_mean_on_blank_shared_support=qc_mean,blank_to_qc_fraction=blank_fraction,
        qc_to_blank_fold=fold,qc_pair_cv=cv,qc_pair_mean=pair_mean,
        blank_observed_zero_with_positive_qc=(blank==0)&(qc_mean>0)&(three['duration_seconds']>0),
        qc_pair_observed_both_zero=(qa==0)&(qb==0)&(two['duration_seconds']>0))
