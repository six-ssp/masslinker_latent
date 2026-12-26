"""Read-only multi-threshold audit. Never infer assay coverage or biological absence."""
import xml.etree.ElementTree as ET
import numpy as np
from .scan_range_semantics_v2 import localname, parameters
from .technical_window_intensity import decode_pair, PROTON

THRESHOLDS = (0., 10., 100., 1000., 10000.)
HIST_EDGES = np.r_[-np.inf, np.arange(-12., 20.01, .25), np.inf]


def window_sums(mz, y, bounds, thresholds):
    order = np.argsort(mz, kind='stable'); mz, y = mz[order], y[order]
    left = np.searchsorted(mz, bounds[:, 0], side='right')
    right = np.searchsorted(mz, bounds[:, 1], side='left'); keep = right > left
    result = np.zeros((len(thresholds), len(bounds)), np.float64)
    for i, threshold in enumerate(thresholds):
        values = np.where(y > threshold, y, 0.)
        if keep.any():
            result[i, keep] = np.add.reduceat(np.r_[values, 0.], np.column_stack([left[keep], right[keep]]).ravel())[::2]
    return result


def inspect(source, neutral_bounds, required_polarities=('positive','negative'), *, allow_tied_rt=False):
    bounds = np.asarray(neutral_bounds, np.float64)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or not np.isfinite(bounds).all() or not np.all(bounds[:,1] > bounds[:,0]):
        raise ValueError('Finite increasing windows required')
    if not required_polarities or not set(required_polarities) <= {'positive','negative'}:
        raise ValueError('Explicit requested polarities required')
    refs={}; stack=[]; declared=None; modes={}
    counts=dict(all_spectra=0,non_mass_spectra=0,other_level=0,positive=0,negative=0)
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
                if int(cv['MS:1000511']['value'])!=1:counts['other_level']+=1
                else:
                    poles=[p for k,p in [('MS:1000130','positive'),('MS:1000129','negative')] if k in cv]
                    if len(poles)!=1:raise ValueError('Exactly one explicit MS1 polarity required')
                    pole=poles[0];rt=cv.get('MS:1000016',{});unit=rt.get('unitAccession')
                    if unit not in ('UO:0000010','UO:0000031'):raise ValueError('Explicit RT seconds/minutes required')
                    t=float(rt['value'])*(60 if unit=='UO:0000031' else 1)
                    d=modes.setdefault(pole,dict(last_t=None,first_t=t,previous=None,integral=np.zeros((5,len(bounds))),integral_square=np.zeros((5,len(bounds))),positive_scans=np.zeros((5,len(bounds)),np.int64),scans=0,histogram=np.zeros(len(HIST_EDGES)-1,np.int64),units={},representation={},positive_points=0,nonpositive_points=0,max_intensity=0.))
                    last_rt = d['last_t']
                    if (not np.isfinite(t) or t<0 or
                            (last_rt is not None and (t<last_rt or (t==last_rt and not allow_tied_rt)))):
                        raise ValueError('RT must increase per polarity; ties require explicit authorization')
                    mz,y=decode_pair(e,refs);v=window_sums(mz,y,bounds+(PROTON if pole=='positive' else -PROTON),THRESHOLDS)
                    if d['last_t'] is not None:
                        dt=t-d['last_t'];d['integral']+=(v+d['previous'])*(.5*dt);d['integral_square']+=(v*v+d['previous']*d['previous'])*(.5*dt)
                    d['last_t']=t;d['previous']=v;d['positive_scans']+=v>0;d['scans']+=1;counts[pole]+=1
                    positive=y[y>0];d['positive_points']+=len(positive);d['nonpositive_points']+=len(y)-len(positive)
                    if len(positive):d['histogram']+=np.histogram(np.log10(positive),HIST_EDGES)[0];d['max_intensity']=max(d['max_intensity'],float(positive.max()))
                    intensity=cv.get('MS:1000515',{});key=intensity.get('unitAccession','unknown')+'|'+intensity.get('unitName','unknown');d['units'][key]=d['units'].get(key,0)+1
                    representation='centroid' if 'MS:1000127' in cv else 'profile' if 'MS:1000128' in cv else 'unknown';d['representation'][representation]=d['representation'].get(representation,0)+1
            e.clear()
            if len(stack)>1:stack[-2].remove(e)
        stack.pop()
    if declared!=counts['all_spectra']:raise ValueError('Incomplete declared spectrum list')
    if not set(required_polarities)<=set(modes):raise ValueError('Missing requested polarity')
    summary=dict(counts=counts,thresholds=list(THRESHOLDS),histogram_log10_edges=['-inf']+HIST_EDGES[1:-1].tolist()+['inf'],polarity={});arrays={}
    for pole,d in modes.items():
        if d['scans']<2 or d['last_t']<=0:raise ValueError('At least two MS1 scans required')
        positive=d['positive_scans'][0]>0;survives=d['positive_scans']>0
        states=np.where(survives,2,np.where(positive[None,:],1,0)).astype(np.uint8)
        moments=np.stack([d['integral']/d['last_t'],np.sqrt(d['integral_square']/d['last_t'])],axis=-1)
        arrays.update({pole+'_moments':moments,pole+'_signal_state':states,pole+'_scan_fraction':(d['positive_scans']/d['scans']).astype(np.float32)})
        summary['polarity'][pole]=dict(scans=d['scans'],first_RT_seconds=d['first_t'],last_RT_seconds=d['last_t'],intensity_units=d['units'],representation=d['representation'],positive_points=d['positive_points'],nonpositive_points=d['nonpositive_points'],max_intensity=d['max_intensity'],histogram_log10_counts=d['histogram'].tolist(),states=[{str(k):int((s==k).sum()) for k in range(3)} for s in states])
    return summary,arrays
