"""Stable linear ridge readout for highly correlated flattened latent tokens."""
from collections import Counter

import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from .probe_diagnostics import aggregate, scores, source_key, validate_records


def training_kernel(x, records, classes):
    validate_records(records)
    if any(r['split'] != 'train' for r in records) or len(classes) != 2:
        raise ValueError('Kernel readouts require binary training records')
    x = np.asarray(x)
    if x.ndim != 2 or len(x) != len(records) or not np.isfinite(x).all():
        raise ValueError('Invalid kernel features')
    scaler = StandardScaler().fit(x)
    xs = scaler.transform(x).astype(np.float64)/np.sqrt(x.shape[1])
    counts = Counter(source_key(r) for r in records)
    weights = np.array([1/counts[source_key(r)] for r in records])
    weights *= len(weights)/weights.sum()
    target = np.array([2*classes[r['label']]-1 for r in records], dtype=np.float64)
    mean_x, mean_y = np.average(xs,axis=0,weights=weights), float(np.average(target,weights=weights))
    weighted = (xs-mean_x)*np.sqrt(weights)[:,None]
    eigen, vectors = np.linalg.eigh(weighted@weighted.T)
    return dict(scaler=scaler, mean_x=mean_x, mean_y=mean_y, weighted=weighted,
                eigen=eigen.clip(min=0), vectors=vectors,
                projected_target=vectors.T@((target-mean_y)*np.sqrt(weights)), dim=x.shape[1])


def predict_grid(kernel, x, alphas):
    xs=kernel['scaler'].transform(x).astype(np.float64)/np.sqrt(kernel['dim'])
    cross=(xs-kernel['mean_x'])@kernel['weighted'].T
    return {float(alpha):cross@(kernel['vectors']@(kernel['projected_target']/(kernel['eigen']+alpha)))
            +kernel['mean_y'] for alpha in alphas}


def score_probabilities(decision):
    positive=expit(decision)
    return np.column_stack([1-positive,positive])


def select_ridge(x, records, classes, folds, alphas=(.001,.01,.1,1.,10.,100.)):
    alphas=sorted(set(float(a) for a in alphas))
    if not alphas or any(not np.isfinite(a) or a<=0 for a in alphas):
        raise ValueError('Positive finite ridge penalties required')
    cv={alpha:[] for alpha in alphas}
    for tr,va in folds:
        train_rows,val_rows=[records[i] for i in tr],[records[i] for i in va]
        if set(map(source_key,train_rows)) & set(map(source_key,val_rows)):
            raise ValueError('Source leakage in ridge selection')
        kernel=training_kernel(x[tr],train_rows,classes)
        for alpha,decision in predict_grid(kernel,x[va],alphas).items():
            sources=aggregate(val_rows,score_probabilities(decision),classes)
            metric=scores([s['truth'] for s in sources.values()],
                          [s['prediction'] for s in sources.values()],2)
            cv[alpha].append(metric['balanced_accuracy'])
    chosen=max(cv,key=lambda a:(np.mean(cv[a]),a))
    kernel=training_kernel(x,records,classes)
    dual=kernel['vectors']@(kernel['projected_target']/(kernel['eigen']+chosen))
    coefficient=kernel['weighted'].T@dual/np.sqrt(kernel['dim'])
    intercept=kernel['mean_y']-np.sqrt(kernel['dim'])*kernel['mean_x']@coefficient
    fitted=dict(mean=kernel['scaler'].mean_,scale=kernel['scaler'].scale_,
                coef=coefficient,intercept=intercept)
    return fitted,dict(selected_alpha=chosen,cv=[dict(alpha=a,fold_balanced_accuracy=v,
        mean=float(np.mean(v))) for a,v in cv.items()],
        feature_scaling='Train-fold standardization followed by 1/sqrt(feature dimension)',
        source_weights='Equal total loss weight per source',
        score_link='Sigmoid of ridge score for acquisition aggregation; uncalibrated',
        selection='Training-source CV only; stronger penalty wins ties')


def predict(fitted,x):
    decision=((x-fitted['mean'])/fitted['scale'])@fitted['coef']+fitted['intercept']
    return score_probabilities(decision)
