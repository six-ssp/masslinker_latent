"""Inspect declared scan bounds versus observed peak extent, without repairing either.

Matching peak extrema is evidence about metadata semantics, NOT proof of the
instrument's acquisition limits. This audit never creates an observability mask.
"""
import base64
from collections import Counter
import xml.etree.ElementTree as ET
import zlib
import numpy as np


def localname(e):
    return e.tag.rsplit('}',1)[-1]


def parameters(e, refs):
    result={}
    for node in e.iter():
        if localname(node)=='cvParam':result[node.attrib['accession']]=node.attrib
        elif localname(node)=='referenceableParamGroupRef':result.update(refs[node.attrib['ref']])
    return result


def mz_array(spectrum, refs):
    found=[]
    for node in spectrum.iter():
        if localname(node)!='binaryDataArray':continue
        cv=parameters(node,refs)
        if 'MS:1000514' not in cv:continue
        if any(k in cv for k in ('MS:1002312','MS:1002313','MS:1002314','MS:1002746','MS:1002747','MS:1002748')):
            raise ValueError('Numpress is not supported by this audit')
        precision=[dtype for key,dtype in [('MS:1000523','<f8'),('MS:1000521','<f4')] if key in cv]
        compression=[key for key in ('MS:1000574','MS:1000576') if key in cv]
        if len(precision)!=1 or len(compression)!=1:raise ValueError('Ambiguous or missing m/z encoding')
        binary=[n for n in node if localname(n)=='binary']
        if len(binary)!=1:raise ValueError('One m/z binary array required')
        payload=base64.b64decode(''.join((binary[0].text or '').split()),validate=True)
        expected=int(spectrum.attrib['defaultArrayLength'])
        # Some exported zero-point spectra have an explicitly empty binary
        # payload despite the compression CV. Accept ONLY this zero/zero case.
        # A nonempty truncated stream or a nonzero declared array still fails.
        if not payload and expected==0 and int(node.attrib.get('encodedLength','0'))!=0:
            raise ValueError('Empty array has nonzero encoded length')
        if compression[0]=='MS:1000574' and (payload or expected!=0):payload=zlib.decompress(payload)
        values=np.frombuffer(payload,dtype=precision[0])
        if len(values)!=int(spectrum.attrib['defaultArrayLength']) or not np.isfinite(values).all():
            raise ValueError('Invalid or incomplete m/z array')
        found.append(values.astype(np.float64))
    if len(found)!=1:raise ValueError('Exactly one m/z array required')
    return found[0]


def inspect_range_semantics(path, polarity, *, absolute_tolerance=1e-6):
    if polarity not in ('positive','negative') or not np.isfinite(absolute_tolerance) or absolute_tolerance<0:
        raise ValueError('Explicit polarity and finite nonnegative tolerance required')
    refs={};stack=[];counts=Counter();declared=None;examples=[];invalid=[];bounds=set();observed_extrema=[]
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
                counts['selected_MS1']+=1;mz=mz_array(e,refs);spans=[];missing=False
                for w in e.iter():
                    if localname(w)!='scanWindow':continue
                    fields=parameters(w,refs)
                    if not all(k in fields for k in ('MS:1000501','MS:1000500')):
                        missing=True;continue
                    spans.append((float(fields['MS:1000501']['value']),float(fields['MS:1000500']['value'])))
                counts['MS1_empty' if len(mz)==0 else 'MS1_single_point' if len(mz)==1 else 'MS1_multiple_points']+=1
                bad=[s for s in spans if not np.isfinite(s).all() or s[0]>=s[1]]
                if bad:
                    counts['MS1_invalid_declared_bounds']+=1
                    # Store strings for nonfinite metadata: never emit JSON NaN.
                    invalid.append(dict(spectrum=e.attrib.get('id'),points=len(mz),declared_bounds=[[str(v) for v in s] for s in bad]))
                if not spans or missing:counts['MS1_missing_declared_bounds']+=1
                if len(spans)==1 and not missing and not bad:
                    lo,hi=spans[0];bounds.add((lo,hi));counts['MS1_single_valid_interval']+=1
                    if len(mz):
                        low,high=float(mz.min()),float(mz.max());observed_extrema.append((low,high))
                        counts['MS1_nonempty_single_valid_interval']+=1
                        exact=lo==low and hi==high
                        close=abs(lo-low)<=absolute_tolerance and abs(hi-high)<=absolute_tolerance
                        counts['MS1_bounds_exactly_equal_observed_extrema']+=int(exact)
                        counts['MS1_bounds_match_extrema_within_tolerance']+=int(close)
                        counts['MS1_peaks_outside_declared_bounds']+=int(low<lo-absolute_tolerance or high>hi+absolute_tolerance)
                        if len(examples)<5:examples.append(dict(spectrum=e.attrib.get('id'),points=len(mz),declared=[lo,hi],observed=[low,high],match=close))
                elif len(spans)>1:counts['MS1_multiple_intervals']+=1
            e.clear()
            if len(stack)>1:stack[-2].remove(e)
        stack.pop()
    if declared!=counts['all_spectra'] or not counts['selected_MS1']:raise ValueError('Incomplete spectrum list or no selected MS1')
    n=counts['MS1_nonempty_single_valid_interval']
    return dict(counts=dict(counts),polarity=polarity,unique_declared_intervals=len(bounds),
                match_fraction=counts['MS1_bounds_match_extrema_within_tolerance']/n if n else None,
                absolute_tolerance_mz=absolute_tolerance,examples=examples,invalid_scans=invalid,
                interpretation='Observed extrema comparisons only. No instrument-range inference, mask generation or raw modification.')
