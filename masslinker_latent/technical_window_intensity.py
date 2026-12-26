"""Method-bound raw-window intensity audit, not chromatographic peak identification.

Integrates sums of recorded centroid/profile intensities inside fixed m/z
windows over a protocol-specified RT interval. No peak alignment, interpolation
of missing samples, blank subtraction or training admission occurs here.
"""
import base64
from collections import Counter
import xml.etree.ElementTree as ET
import zlib
import numpy as np
from .scan_range_semantics_v2 import parameters,localname

PROTON=1.0072764665789


def decode_pair(spectrum,refs):
    arrays={};expected=int(spectrum.attrib['defaultArrayLength'])
    if expected<0:raise ValueError('Negative point count')
    for node in spectrum.iter():
        if localname(node)!='binaryDataArray':continue
        cv=parameters(node,refs)
        names=[name for key,name in [('MS:1000514','mz'),('MS:1000515','intensity')] if key in cv]
        if not names:continue
        if len(names)!=1 or names[0] in arrays:raise ValueError('Ambiguous or duplicate spectrum array')
        if any(k in cv for k in ('MS:1002312','MS:1002313','MS:1002314','MS:1002746','MS:1002747','MS:1002748')):
            raise ValueError('Numpress unsupported')
        precision=[dtype for key,dtype in [('MS:1000523','<f8'),('MS:1000521','<f4')] if key in cv]
        compression=[key for key in ('MS:1000574','MS:1000576') if key in cv]
        if len(precision)!=1 or len(compression)!=1:raise ValueError('Missing or ambiguous binary encoding')
        children=[n for n in node if localname(n)=='binary']
        if len(children)!=1:raise ValueError('One binary element required')
        payload=base64.b64decode(''.join((children[0].text or '').split()),validate=True)
        if not payload and expected==0 and int(node.attrib.get('encodedLength','0'))!=0:
            raise ValueError('Contradictory empty encoded length')
        if compression[0]=='MS:1000574' and (payload or expected):payload=zlib.decompress(payload)
        values=np.frombuffer(payload,dtype=precision[0]).astype(np.float64)
        if len(values)!=expected or not np.isfinite(values).all():raise ValueError('Incomplete or nonfinite array')
        arrays[names[0]]=values
    if set(arrays)!={'mz','intensity'} or (arrays['intensity']<0).any():raise ValueError('Aligned nonnegative intensity and m/z required')
    return arrays['mz'],arrays['intensity']


def window_scan_values(mz,intensity,bounds,threshold=1000.):
    order=np.argsort(mz,kind='stable');mz=mz[order];y=intensity[order]
    left=np.searchsorted(mz,bounds[:,0],side='right');right=np.searchsorted(mz,bounds[:,1],side='left')
    # A narrow window with no peaks has left == right. Boundaries are excluded
    # to match the encoder's existing m/z window convention.
    values=[]
    for point_values in (y,np.where(y>=threshold,y,0),(y>0).astype(np.int64),(y>=threshold).astype(np.int64)):
        prefix=np.r_[0,np.cumsum(point_values,dtype=np.float64 if point_values.dtype.kind=='f' else np.int64)]
        values.append(prefix[right]-prefix[left])
    return values


def interval_area(previous,current,t0,t1,lower,upper):
    if t1<t0:raise ValueError('Nonmonotonic MS1 retention time')
    left=max(t0,lower);right=min(t1,upper)
    if right<=left:return np.zeros_like(previous)
    alpha=(left-t0)/(t1-t0);beta=(right-t0)/(t1-t0)
    a=(1-alpha)*previous+alpha*current;b=(1-beta)*previous+beta*current
    return .5*(a+b)*(right-left)


def inspect_intensity(path,windows,polarity,rt_seconds,nominal_mz=(50.,1700.),threshold=1000.):
    if polarity not in ('positive','negative'):raise ValueError('Explicit observed polarity required')
    lower,upper=map(float,rt_seconds)
    if not np.isfinite([lower,upper,threshold]).all() or lower>=upper or threshold<=0:raise ValueError('Valid method RT and threshold required')
    bounds=np.asarray(windows,np.float64)+(PROTON if polarity=='positive' else -PROTON)
    if bounds.ndim!=2 or bounds.shape[1]!=2 or not np.isfinite(bounds).all() or (bounds[:,0]>=bounds[:,1]).any():raise ValueError('Finite increasing windows required')
    nominal=np.asarray(nominal_mz,np.float64)
    if nominal.shape!=(2,) or not np.isfinite(nominal).all() or nominal[0]>=nominal[1]:raise ValueError('Documented nominal range required')
    area=np.zeros((2,len(bounds)));positive=np.zeros(len(bounds),np.int64);retained=positive.copy();scan_detected=positive.copy()
    refs={};stack=[];counts=Counter();declared=None;previous=None;previous_time=None;first_time=None;last_time=None;maximum_gap=0.
    for event,e in ET.iterparse(path,events=('start','end')):
        tag=localname(e)
        if event=='start':
            stack.append(e)
            if tag=='spectrumList':declared=int(e.attrib['count'])
            continue
        if tag=='referenceableParamGroup':refs[e.attrib['id']]=parameters(e,refs)
        if tag=='spectrum':
            counts['all_spectra']+=1;cv=parameters(e,refs)
            modes=[p for key,p in [('MS:1000130','positive'),('MS:1000129','negative')] if key in cv]
            if int(cv.get('MS:1000511',{}).get('value','-1'))==1 and modes==[polarity]:
                counts['selected_MS1']+=1;mz,y=decode_pair(e,refs)
                rt=cv.get('MS:1000016',{});unit=rt.get('unitAccession')
                if unit not in ('UO:0000010','UO:0000031'):raise ValueError('Explicit seconds/minutes RT required')
                timestamp=float(rt['value'])*(60 if unit=='UO:0000031' else 1)
                if not np.isfinite(timestamp) or timestamp<0:raise ValueError('Invalid retention time')
                total,kept,p,k=window_scan_values(mz,y,bounds,threshold);current=np.stack([total,kept])
                if previous is not None:
                    area+=interval_area(previous,current,previous_time,timestamp,lower,upper)
                    maximum_gap=max(maximum_gap,timestamp-previous_time)
                else:first_time=timestamp
                previous=current;previous_time=timestamp;last_time=timestamp
                if lower<=timestamp<=upper:
                    counts['MS1_inside_analysis_RT']+=1;positive+=p;retained+=k;scan_detected+=(p>0)
                    counts['centroid_MS1_inside_RT' if 'MS:1000127' in cv else 'profile_MS1_inside_RT' if 'MS:1000128' in cv else 'unknown_representation_MS1_inside_RT']+=1
                    counts['empty_MS1_inside_RT']+=int(not len(mz))
            e.clear()
            if len(stack)>1:stack[-2].remove(e)
        stack.pop()
    if declared!=counts['all_spectra'] or not counts['selected_MS1'] or not counts['MS1_inside_analysis_RT']:raise ValueError('Incomplete spectrum list or missing analysis scans')
    if first_time>lower or last_time<upper:raise ValueError('Raw acquisition does not bracket the full documented analysis RT interval')
    if not np.isfinite(area).all() or (area<0).any():raise ValueError('Invalid integrated window intensity')
    return dict(counts=dict(counts),analysis_RT_seconds=[lower,upper],observed_RT_seconds=[first_time,last_time],
        maximum_MS1_gap_seconds=maximum_gap,nominal_method_mz=nominal.tolist(),threshold=threshold,
        units='Sum of recorded intensity within m/z window integrated over actual RT seconds; not concentration or aligned peak area.',
        range_policy='Protocol nominal range only; mzML peak-extrema scanWindow ignored as an acquisition mask.'),dict(
        area_all_points=area[0],area_above_threshold=area[1],positive_counts=positive,threshold_counts=retained,
        detected_scan_counts=scan_detected,within_nominal_method_range=(bounds[:,0]>=nominal[0])&(bounds[:,1]<=nominal[1]))


def compare_intensities(qc_arrays,blank_arrays):
    if len(qc_arrays)<2 or len(blank_arrays)<2:raise ValueError('Repeated QC and extraction controls required')
    qc=np.stack([a['area_all_points'] for a in qc_arrays]);blank=np.stack([a['area_all_points'] for a in blank_arrays])
    if qc.ndim!=2 or blank.shape[1:]!=qc.shape[1:] or not np.isfinite(qc).all() or not np.isfinite(blank).all() or (qc<0).any() or (blank<0).any():
        raise ValueError('Aligned finite nonnegative window areas required')
    qmean=qc.mean(0);bmean=blank.mean(0);rsd=np.full(len(qmean),np.nan);ratio=rsd.copy()
    np.divide(qc.std(0,ddof=1),qmean,out=rsd,where=qmean>0);np.divide(qmean,bmean,out=ratio,where=bmean>0)
    comparable=np.logical_and.reduce([a['within_nominal_method_range'] for a in qc_arrays+blank_arrays])
    return dict(within_nominal_method_range=comparable,qc_mean_area=qmean,blank_mean_area=bmean,qc_area_RSD=rsd,
        mean_QC_to_blank_area_ratio=ratio,positive_QC_with_zero_recorded_blank=(qmean>0)&(bmean==0),
        qc_positive_detection_fraction=np.mean([a['positive_counts']>0 for a in qc_arrays],axis=0),
        qc_threshold_detection_fraction=np.mean([a['threshold_counts']>0 for a in qc_arrays],axis=0),
        blank_positive_detection_fraction=np.mean([a['positive_counts']>0 for a in blank_arrays],axis=0),
        blank_threshold_detection_fraction=np.mean([a['threshold_counts']>0 for a in blank_arrays],axis=0))
