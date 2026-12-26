"""Locked multi-representation transport scoring; no fitting or threshold tuning."""
import numpy as np
from sklearn.metrics import roc_auc_score
from .external_pd import CLASSES
from .probe_diagnostics import aggregate, scores, stratified_picks

def score_transfer(rows, probabilities, comparisons, methods, repeats=2000, seed=42):
    METHODS=tuple(methods)
    if len(set(METHODS))!=len(METHODS) or 'raw_rbf' not in METHODS:
        raise ValueError('Unique declared methods including raw_rbf required')
    if set(probabilities) != set(METHODS):
        raise ValueError('All declared methods are required')
    for p in probabilities.values():
        p=np.asarray(p)
        if p.shape!=(len(rows),2) or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.allclose(p.sum(1),1,rtol=0,atol=1e-12):
            raise ValueError('Finite normalized binary probabilities required')
    pairs=[text.split(' minus ') for text in comparisons]
    if any(len(pair)!=2 or any(name not in METHODS for name in pair) for pair in pairs):
        raise ValueError('Declared method comparisons required')
    sources={name:aggregate(rows,probabilities[name],CLASSES) for name in METHODS}
    keys=sorted(sources['raw_rbf'])
    truth=np.array([sources['raw_rbf'][k]['truth'] for k in keys])
    if set(truth)!={0,1}:
        raise ValueError('Both source classes required')
    positive={name:np.array([sources[name][k]['probabilities'][1] for k in keys]) for name in METHODS}
    def metrics(p,ix):
        y=truth[ix];pred=p[ix]>.5
        return dict(balanced_accuracy=float(np.mean([np.mean(pred[y==c]==c) for c in (0,1)])),AUROC=float(roc_auc_score(y,p[ix])))
    full=np.arange(len(keys));result={}
    for name,p in positive.items():
        result[name]=dict(scores(truth,(p>.5).astype(int),2),**{'AUROC':float(roc_auc_score(truth,p))})
    boot={name:{k:[] for k in ('balanced_accuracy','AUROC')} for name in METHODS}
    for ix in stratified_picks(truth,repeats,seed):
        for name,p in positive.items():
            for k,v in metrics(p,ix).items():boot[name][k].append(v)
    for name in METHODS:
        for k in boot[name]:result[name][k+'_ci95']=np.percentile(boot[name][k],[2.5,97.5]).tolist()
    paired={}
    for text,(a,b) in zip(comparisons,pairs):
        paired[text.replace(' minus ','_minus_')]={k:dict(difference=result[a][k]-result[b][k],
            conditional_ci95=np.percentile(np.array(boot[a][k])-np.array(boot[b][k]),[2.5,97.5]).tolist()) for k in boot[a]}
    return dict(n_sources=len(keys),class_counts=np.bincount(truth,minlength=2).tolist(),metrics=result,paired=paired,sources=sources,
        uncertainty='Class-stratified source bootstrap conditional on fixed source-fitted models')
