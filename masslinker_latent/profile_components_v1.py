"""Separate scan evidence from continuous-time evidence; no population fitting."""
import numpy as np

CHANNELS=(['time_mean','time_rms','scan_mean','scan_rms','scan_max',
           'positive_given_supported_scan_fraction','scan_support_fraction','time_support_fraction']
          +[f'bin_{i}_time_mean' for i in range(8)]
          +[f'bin_{i}_time_rms' for i in range(8)]
          +[f'bin_{i}_time_support_fraction' for i in range(8)])
INTENSITY_CHANNELS=list(range(5))+list(range(8,24))


def profile_components(arrays):
    """Produce W×32 values and a mask PER COMPONENT, not one mask per window.

    Intensity channels use log1p; fractions retain their original scale.
    Scan mean/RMS weight supported scans equally and do not imply RT coverage.
    Coverage is technical evidence, including a known zero support fraction.
    """
    y=np.asarray(arrays['profile_window_mean'],np.float64);known=np.asarray(arrays['support'])
    rt=np.asarray(arrays['rt_seconds'],np.float64)
    if y.ndim!=2 or known.shape!=y.shape or known.dtype!=bool or rt.shape!=(len(y),) or len(rt)<2:
        raise ValueError('Aligned profile trace and Boolean scan support required')
    if not np.isfinite(rt).all() or (np.diff(rt)<=0).any() or not np.isfinite(y[known]).all() or (y[known]<0).any():
        raise ValueError('Ordered RT and finite nonnegative supported intensities required')
    clean=np.where(known,y,0.);count=known.sum(0);observed=count>0;windows=y.shape[1]
    peak=clean.max(0)
    # Scale before summing or squaring, so even isolated large finite values
    # cannot overflow a scan moment merely because its time integral is unknown.
    relative=np.divide(clean,peak[None,:],out=np.zeros_like(clean),where=peak[None,:]>0)
    scan_mean=peak*(relative.sum(0)/np.maximum(count,1))
    scan_rms=peak*np.sqrt((relative**2).sum(0)/np.maximum(count,1))
    positive=(known&(clean>0)).sum(0)
    np.testing.assert_array_equal(arrays['supported_scan_count'],count)
    np.testing.assert_array_equal(arrays['positive_profile_scan_count'],positive)
    whole=np.asarray(arrays['whole_available']);bins=np.asarray(arrays['bin_available'])
    if whole.shape!=(windows,) or bins.shape!=(windows,8) or whole.dtype!=bool or bins.dtype!=bool:
        raise ValueError('Explicit whole and bin availability required')
    if (whole&~observed).any() or (bins.any(1)&~whole).any():
        raise ValueError('Time support cannot exist without scan evidence')
    values=np.zeros((windows,32),np.float64);available=np.zeros_like(values,dtype=bool)
    values[:,0]=np.where(whole,arrays['whole_mean'],0.)
    values[:,1]=np.where(whole,arrays['whole_rms'],0.)
    values[:,2:5]=np.stack([scan_mean,scan_rms,peak],1)
    values[:,5]=np.divide(positive,count,out=np.zeros(windows),where=observed)
    values[:,6]=count/len(rt);values[:,7]=arrays['whole_coverage_fraction']
    values[:,8:16]=np.where(bins,arrays['bin_mean'],0.)
    values[:,16:24]=np.where(bins,arrays['bin_rms'],0.)
    values[:,24:]=arrays['bin_coverage_fraction']
    available[:,:2]=whole[:,None];available[:,2:6]=observed[:,None]
    available[:,6:8]=True;available[:,8:16]=bins;available[:,16:24]=bins;available[:,24:]=True
    if not np.isfinite(values).all() or (values<0).any():raise ValueError('Invalid known component value')
    fractions=[5,6,7]+list(range(24,32))
    if (values[:,fractions]>1+1e-12).any():raise ValueError('Fractions outside observed range')
    values[:,fractions]=np.clip(values[:,fractions],0.,1.)
    values[:,INTENSITY_CHANNELS]=np.log1p(values[:,INTENSITY_CHANNELS])
    values[~available]=0.
    state=np.where(~observed,0,np.where(whole,2,1)).astype(np.uint8)
    result=values.astype(np.float32)
    if not np.isfinite(result).all():raise FloatingPointError('Nonfinite float32 profile component')
    # A sign-bearing scan fraction remains available even if an extremely tiny
    # log-intensity rounds to zero in float32. Report that conversion explicitly.
    underflow=int(((values>0)&(result==0)&available).sum())
    if not np.array_equal(result[:,5]>0,positive>0):raise ValueError('Positive scan evidence lost in conversion')
    return dict(values=result,known=available,observation_state=state,has_supported_scan=observed,
                positive_profile_scan_count=positive.astype(np.int64),supported_scan_count=count.astype(np.int64)),dict(
        format='profile_component_channels_v1',channels=CHANNELS,log1p_channels=INTENSITY_CHANNELS,
        windows=windows,components=32,float32_positive_underflows=underflow,
        isolated_positive_windows=int(((positive>0)&~whole).sum()),
        state_definition={'0':'no supported scan','1':'supported scans without supported time interval','2':'supported time interval'},
        normalization_fitted=False,labels_used=False,
        limitations='Candidate representation, not compatible with historical raw moments or RBF checkpoints. Supported-scan selection may depend on signal; max can amplify outliers. Values are not confirmed metabolites or biological absence.')
