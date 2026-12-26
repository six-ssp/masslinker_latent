"""Source-grouped nested evaluation. These are development comparisons, not SOTA claims."""
from collections import Counter
import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from .probe_diagnostics import source_key, aggregate, validate_records

GRIDS = {
    'rbf_svm': [dict(C=c, gamma=g) for c in [0.1,1.,10.,100.] for g in ['scale',0.0001]],
    'extra_trees': [dict(min_samples_leaf=leaf,max_features=features) for leaf in [1,3,8] for features in ['sqrt',0.3]],
    'xgboost': [dict(max_depth=depth,reg_lambda=reg) for depth in [2,4,6] for reg in [1.,10.]],
}

def validate_partition(rows, train, held):
    train=list(map(int,train));held=list(map(int,held))
    if (not train or not held or len(set(train))!=len(train) or len(set(held))!=len(held)
        or set(train)&set(held) or set(train)|set(held)!=set(range(len(rows)))):
        raise ValueError('A disjoint complete index partition is required')
    a=[rows[i] for i in train];b=[rows[i] for i in held]
    if set(map(source_key,a))&set(map(source_key,b)):raise ValueError('Source crosses folds')
    ha={r['source_sha256'] for r in a if r.get('source_sha256')};hb={r['source_sha256'] for r in b if r.get('source_sha256')}
    if ha&hb:raise ValueError('Identical raw content crosses folds')

def source_weights(rows):
    counts=Counter(map(source_key,rows));w=np.array([1/counts[source_key(r)] for r in rows]);return w*len(w)/w.sum()

def make_model(kind, params):
    if kind=='rbf_svm':return SVC(**params,probability=False,cache_size=256,random_state=42)
    if kind=='extra_trees':return ExtraTreesClassifier(**params,n_estimators=400,n_jobs=1,random_state=42)
    if kind=='xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(**params,n_estimators=400,learning_rate=.03,subsample=.9,colsample_bytree=.8,
            min_child_weight=3,objective='binary:logistic',eval_metric='logloss',tree_method='hist',device='cpu',n_jobs=1,random_state=42)
    raise ValueError(kind)

def fit(kind, params, values, rows, classes):
    scaler=StandardScaler().fit(values) if kind=='rbf_svm' else None
    x=scaler.transform(values) if scaler else values
    model=make_model(kind,params);model.fit(x,np.array([classes[r['label']] for r in rows]),sample_weight=source_weights(rows))
    if model.classes_.tolist()!=[0,1]:raise ValueError('Both classes required')
    return scaler,model

def probabilities(bundle, values):
    scaler,model=bundle;x=scaler.transform(values) if scaler else values
    if isinstance(model,SVC):
        # No hidden row-level Platt CV: these are uncalibrated decision scores.
        p=expit(model.decision_function(x));return np.column_stack([1-p,p])
    return np.asarray(model.predict_proba(x),np.float64)

def metrics(sources):
    y=[v['truth'] for v in sources.values()];p=[v['prediction'] for v in sources.values()]
    return dict(balanced_accuracy=float(balanced_accuracy_score(y,p)),AUROC_class1=float(roc_auc_score(y,[v['probabilities'][1] for v in sources.values()])),sources=len(y))

def select_training_only(kind, values, rows, classes, inner_folds, grid=None):
    validate_records(rows)
    if set(classes.values())!={0,1}:raise ValueError('Binary reviewed class mapping required')
    for f in inner_folds:validate_partition(rows,f['train_indices'],f['heldout_indices'])
    trials=[]
    for params in (GRIDS[kind] if grid is None else grid):
        results=[]
        for f in inner_folds:
            a=np.asarray(f['train_indices']);b=np.asarray(f['heldout_indices']);ra=[rows[i] for i in a];rb=[rows[i] for i in b]
            model=fit(kind,params,values[a],ra,classes)
            results.append(metrics(aggregate(rb,probabilities(model,values[b]),classes))['balanced_accuracy'])
        trials.append(dict(parameters=params,fold_BA=results,mean_BA=float(np.mean(results))))
    # Declared grid order breaks ties; never inspect outer held-out outcomes.
    selected=max(range(len(trials)),key=lambda i:trials[i]['mean_BA'])
    return fit(kind,trials[selected]['parameters'],values,rows,classes),dict(selected=selected,trials=trials)
