"""Supplementary same-fold readout and paired guard diagnostics. No model selection."""
from collections import Counter
import os

import numpy as np
from masslinker_latent.fm2 import eval_seven as seven
from .base import GPU, INPUT, LOCAL, check, read, require, store
from .score_a import FOLDS, MANIFEST, SEVEN, ci, parse


def auc_draws(y, scores, u, v):
    x = np.asarray(scores)
    a, b = x[y,None],x[None,~y]
    return ((u @ ((a>b) + .5*(a==b))) * v).sum(axis=1)


def common_three(targets, train):
    counts = Counter(targets[train].ravel())
    return sorted(counts, key=lambda key: (-counts[key],key))[:3]


def same_fold():
    """Keep the exact same split, T2 preprocessing and 10 reference panel as A.
    Use Ridge only to rank, with no threshold search in this comparison.
    """
    from .pilot import data
    evidence = read(LOCAL/'score_a/receipt.json')
    result = read(require(LOCAL/'score_a/result.json', evidence['result']))
    manifest = read(require(INPUT/'manifest.json',MANIFEST))
    vocab = set(read(require(LOCAL.parents[3]/'assets/schema.json',
                             manifest['pins']['schema']))['pathways'])
    y = np.load(require(INPUT/'labels.npy',manifest['files']['labels.npy'])).astype(bool)
    values = {}
    for tag in FOLDS:
        rows, meta, z = data(int(tag[-1]))
        train, test, top = (rows[k] for k in ('train','test','top3'))
        source = meta['study'][train]
        g = seven.gram(z['real'].reshape(len(y),-1).numpy())
        model = seven.score((g,),train,test,rows['train_y'],source,len(train))[0]
        prior = set(common_three(top,train))
        path = require(GPU/tag/'predictions.json',evidence['predictions'][tag])
        pred = {i:(s,parse(t,ended,vocab)[1]) for i,a,t,ended,s in read(path) if a=='real'}
        check(set(pred)==set(test),'same-fold rows')
        for s in np.unique(meta['study'][test]):
            ix = np.flatnonzero(meta['study'][test]==s)
            ids = test[ix]
            key = (SEVEN[s] if s<7 else 'polar' if s==8 else
                   'hz_all' if tag=='A0' else 'hz_cv')
            labels = y[ids]
            u,v = seven.draws(labels, int(s))
            w = np.empty((len(u),len(ids)))
            w[:,labels],w[:,~labels] = u*labels.mean(),v*(~labels).mean()
            ridge = auc_draws(labels,model[ix],u,v)
            real = auc_draws(labels,[pred[i][0] for i in ids],u,v)
            freq = w @ np.array([len(prior.intersection(top[i]))/3 for i in ids])
            hit = w @ np.array([len(set(pred[i][1]).intersection(top[i]))/3 for i in ids])
            np.testing.assert_allclose(ci(real),result['panels'][key]['real']['auc'],atol=1.e-10)
            np.testing.assert_allclose(ci(hit),result['panels'][key]['real']['top3'],atol=1.e-10)
            values[key] = dict(ridge=ridge,delta=real-ridge,common=freq,gain=hit-freq)
    for k,weights in [('seven',seven.COUNTS[:7]),('macro',None)]:
        values[k] = {m:np.average([values[s][m] for s in SEVEN],weights=weights,axis=0)
                     for m in values[SEVEN[0]]}
    return {k:{m:ci(r) for m,r in row.items()} for k,row in values.items()}


def changes(x,y):
    """Exact two-sided binomial sign test on discordant protocol checks."""
    from scipy.stats import binomtest
    win = int(np.sum(x & ~y))
    loss = int(np.sum(~x & y))
    return dict(win=win,loss=loss,net=(win-loss)/len(x),
                p=float(binomtest(win,win+loss).pvalue) if win+loss else 1.)


def guard_pairs():
    from . import cards as c
    from .cards_audit import _stream
    manifest = read(require(INPUT/'manifest.json',MANIFEST))
    with np.load(require(INPUT/'meta.npz',manifest['files']['meta.npz'])) as m:
        study,swap = m['study'],m['swap']
    approved = frozenset(c.read(c.BASE/'m4_qwen_v1/input/verified.json',c.REVIEW)['hashes'])
    tables = {tag:_stream(tag,study,swap,approved,c._blocked())[0] for tag in ('B0','M40')}
    out = {}
    for site,s in [('hz',7),('polar',8)]:
        ids = np.flatnonzero(study==s)
        def valid(tag,arm):
            return np.array([tables[tag][arm][i]['guard_ok'] for i in ids],dtype=bool)
        out[site] = {arm:changes(valid('B0',arm),valid('M40',arm))
                     for arm in tables['B0']}
        for tag in tables:
            out[site][tag+'_real_zero'] = changes(valid(tag,'real'),valid(tag,'zero'))
    return out


if __name__=='__main__':
    import sys
    check(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU only')
    os.umask(0o077)
    mode = sys.argv[1]
    run = {'a':same_fold, 'b':guard_pairs}[mode]
    print('paired',mode,store(LOCAL/f'paired_{mode}.json',run()))
