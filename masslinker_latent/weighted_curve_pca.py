"""Training-only weighted PCA control for the learned curve pathway encoder."""
import numpy as np
from sklearn.utils.extmath import randomized_svd


def fit_weighted_pca(normalized,weights,rows,rank=1024,seed=42):
    x=np.asarray(normalized,dtype=np.float64);w=np.asarray(weights,dtype=np.float64)
    if x.ndim!=2 or len(x)!=len(rows) or w.shape!=(len(x),) or not np.isfinite(x).all():
        raise ValueError('Finite training matrix aligned with rows and weights required')
    if not np.isfinite(w).all() or (w<=0).any() or not np.isclose(w.sum(),1.,rtol=0,atol=1e-12):
        raise ValueError('Positive normalized training weights required')
    if any(r.get('split')!='train' or r.get('label') for r in rows):
        raise ValueError('PCA may use only unlabelled training rows')
    if type(rank)is not int or not 1<=rank<=min(len(x)-1,x.shape[1]):
        raise ValueError('Rank must fit the centered training matrix')
    center=w@x;centered=x-center
    weighted=centered*np.sqrt(w[:,None]);total=float(np.square(weighted).sum())
    if not np.isfinite(total) or total<=0:raise ValueError('No finite training variance to retain')
    _,singular,components=randomized_svd(weighted,n_components=rank,n_oversamples=16,n_iter=4,
        power_iteration_normalizer='QR',transpose='auto',flip_sign=True,random_state=seed)
    return dict(center=center.astype(np.float32),components=components.astype(np.float32),
                weighted_variance=singular**2,total_weighted_variance=np.array(total),
                explained_variance_ratio=singular**2/total)


def project(normalized,artifact,rank):
    x=np.asarray(normalized,dtype=np.float32)
    c=artifact['components'];center=artifact['center']
    if x.ndim!=2 or x.shape[1]!=len(center) or type(rank)is not int or not 1<=rank<=len(c):
        raise ValueError('Compatible projection dimensions required')
    return (x-center)@c[:rank].T
