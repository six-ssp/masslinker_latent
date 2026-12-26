"""Training-only normalization matching the study/polarity/source sampler."""
from collections import defaultdict
import numpy as np


def fit_balanced_normalizer(curves,rows):
    x=np.asarray(curves)
    if x.ndim!=3 or x.shape[0]!=len(rows) or x.shape[2]!=2 or not len(rows) or not np.isfinite(x).all():
        raise ValueError('Finite curve arrays aligned with training records required')
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)));seen=set()
    for i,r in enumerate(rows):
        if r.get('split')!='train' or r.get('label') or not r.get('study_id') or not r.get('source_group'):
            raise ValueError('Only unlabelled training study/source records may fit normalization')
        if r.get('polarity') not in {'positive','negative'} or not r.get('sample_id') or r['sample_id'] in seen:
            raise ValueError('Distinct acquisitions and resolved polarities required')
        seen.add(r['sample_id']);groups[r['study_id']][r['polarity']][r['source_group']].append(i)
    weights=np.zeros(len(rows),np.float64)
    for poles in groups.values():
        for sources in poles.values():
            for indices in sources.values():weights[indices]=1/(len(groups)*len(poles)*len(sources)*len(indices))
    if not np.isclose(weights.sum(),1.,rtol=0,atol=1e-12):raise ValueError('Invalid sampler weights')
    means=[];scales=[]
    for polarity in ['positive','negative']:
        ids=[i for i,r in enumerate(rows) if r['polarity']==polarity]
        if not ids:raise ValueError('Both polarities required to fit the intended encoder')
        w=weights[ids]/weights[ids].sum();part=x[ids].astype(np.float64)
        mean=np.einsum('n,nwc->wc',w,part)
        variance=np.einsum('n,nwc->wc',w,(part-mean)**2)
        means.append(mean);scales.append(np.maximum(np.sqrt(variance),1.))
    return np.asarray(means,np.float32),np.asarray(scales,np.float32),weights
