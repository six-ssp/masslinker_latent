"""Stream explicitly declared MS1 modes; only requested modes must be present.

Unknown coverage remains unknown. Intensity sums are method-bound descriptors,
not aligned metabolite concentrations. All observed modes are reported.
"""
import xml.etree.ElementTree as ET
import numpy as np
from .scan_range_semantics_v2 import localname,parameters
from .technical_window_intensity import decode_pair,PROTON

def sums(mz,y,bounds,threshold):
    order=np.argsort(mz,kind='stable');mz=mz[order];y=y[order]
    left=np.searchsorted(mz,bounds[:,0],side='right');right=np.searchsorted(mz,bounds[:,1],side='left');keep=right>left
    values=np.where(y>threshold,y,0.);result=np.zeros(len(bounds))
    if keep.any():result[keep]=np.add.reduceat(np.r_[values,0.],np.column_stack([left[keep],right[keep]]).ravel())[::2]
    return result

def inspect(source,neutral_bounds,required_polarities=('positive','negative')):
    if not required_polarities or not set(required_polarities)<={'positive','negative'}:raise ValueError('Explicit requested polarities required')
    bounds=np.asarray(neutral_bounds,np.float64)
    if bounds.ndim!=2 or bounds.shape[1]!=2 or not np.isfinite(bounds).all() or not np.all(bounds[:,1]>bounds[:,0]):raise ValueError('Finite increasing windows required')
    times={p:[] for p in ['positive','negative']};raw={p:[] for p in times};cut={p:[] for p in times};refs={};stack=[];declared=None
    counts=dict(all_spectra=0,non_mass_spectra=0,other_level=0,positive=0,negative=0);representation={p:{} for p in times}
    for event,e in ET.iterparse(source,events=('start','end')):
        name=localname(e)
        if event=='start':
            stack.append(e)
            if name=='spectrumList':declared=int(e.attrib['count'])
            continue
        if name=='referenceableParamGroup':refs[e.attrib['id']]=parameters(e,refs)
        if name=='spectrum':
            counts['all_spectra']+=1;cv=parameters(e,refs)
            if 'MS:1000804' in cv:
                if {'MS:1000511','MS:1000579','MS:1000580','MS:1000130','MS:1000129','MS:1000514'}&cv.keys():raise ValueError('Conflicting optical and mass metadata')
                if 'MS:1000617' not in cv:raise ValueError('Explicit optical spectrum missing wavelength array')
                counts['non_mass_spectra']+=1
            else:
                if 'MS:1000511' not in cv:raise ValueError('Mass spectrum missing explicit MS level')
                level=int(cv['MS:1000511']['value'])
                if level!=1:counts['other_level']+=1
                else:
                    modes=[p for k,p in [('MS:1000130','positive'),('MS:1000129','negative')] if k in cv]
                    if len(modes)!=1:raise ValueError('Exactly one explicit MS1 polarity required')
                    pole=modes[0];rt=cv.get('MS:1000016',{});unit=rt.get('unitAccession')
                    if unit not in ('UO:0000010','UO:0000031'):raise ValueError('Explicit RT seconds/minutes required')
                    t=float(rt['value'])*(60 if unit=='UO:0000031' else 1)
                    if not np.isfinite(t) or t<0 or (times[pole] and t<=times[pole][-1]):raise ValueError('Strictly increasing nonnegative RT per polarity required')
                    mz,y=decode_pair(e,refs);ion_bounds=bounds+(PROTON if pole=='positive' else -PROTON)
                    raw[pole].append(sums(mz,y,ion_bounds,0.));cut[pole].append(sums(mz,y,ion_bounds,1000.));times[pole].append(t);counts[pole]+=1
                    mode='centroid' if 'MS:1000127' in cv else 'profile' if 'MS:1000128' in cv else 'unknown';representation[pole][mode]=representation[pole].get(mode,0)+1
            e.clear()
            if len(stack)>1:stack[-2].remove(e)
        stack.pop()
    if declared!=counts['all_spectra']:raise ValueError('Incomplete declared spectrum list')
    arrays={};summary=dict(counts=counts,representation=representation,polarity={})
    for pole in times:
        if not times[pole] and pole not in required_polarities:continue
        t=np.asarray(times[pole]);a=np.asarray(raw[pole]);b=np.asarray(cut[pole])
        if len(t)<2 or t[-1]<=0:raise ValueError('Each requested or observed polarity requires at least two MS1 scans')
        def moments(y):return np.column_stack([np.trapezoid(y,x=t,axis=0)/t[-1],np.sqrt(np.trapezoid(y*y,x=t,axis=0)/t[-1])])
        positive=(a>0).any(0);survives=(b>0).any(0);state=np.where(survives,2,np.where(positive,1,0)).astype(np.uint8)
        arrays.update({pole+'_raw_moments':moments(a),pole+'_thresholded_moments':moments(b),pole+'_signal_state':state,pole+'_positive_scan_fraction':(a>0).mean(0).astype(np.float32),pole+'_thresholded_scan_fraction':(b>0).mean(0).astype(np.float32)})
        summary['polarity'][pole]=dict(scans=len(t),first_RT_seconds=float(t[0]),last_RT_seconds=float(t[-1]),states={str(k):int((state==k).sum()) for k in range(3)})
    return summary,arrays
