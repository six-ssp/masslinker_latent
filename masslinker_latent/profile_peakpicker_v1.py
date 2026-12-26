"""Explicit writable native-array boundary for the optional OpenMS comparison."""
import numpy as np


def pick_full_profile(mz, intensity, picker, oms):
    x=np.array(mz,dtype=np.float64,order='C',copy=True)
    y=np.array(intensity,dtype=np.float64,order='C',copy=True)
    if x.ndim!=1 or x.shape!=y.shape or len(x)<3 or not np.isfinite(x).all() or not np.isfinite(y).all() or (np.diff(x)<=0).any() or (y<0).any():
        raise ValueError('Finite strictly increasing profile coordinates required')
    spectrum=oms.MSSpectrum();spectrum.set_peaks((x,y));spectrum.setMSLevel(1);spectrum.setType(oms.SpectrumSettings.SpectrumType.PROFILE)
    output=oms.MSSpectrum();picker.pick(spectrum,output)
    return output.get_peaks()
