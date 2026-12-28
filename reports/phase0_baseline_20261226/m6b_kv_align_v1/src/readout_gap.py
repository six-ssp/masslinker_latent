"""Post-hoc readout bridge on five development studies only.

One fixed order. No sweep, no new endpoints, no model selection. Verify both
ends against the signed A2 receipt before reporting intermediate comparisons.
"""
from pathlib import Path
import os

import numpy as np
from scipy.linalg import solve

from masslinker_latent.fm.evaluation import _weights
from masslinker_latent.fm2 import eval_seven as seven
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.base import (
    INPUT, check, read, require, sha, store)
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.inputs import frozen
from .aprobe import FOLD_PIN, LOCAL, MANIFEST, RIDGE_PIN, SITES, ci

METHODS = ('m1', 'ref', 'equal', 'recenter', 'zunit', 'probe')
TAGS = tuple(SITES)[:5]


def solve_one(train, test, y, w, z, unit, query_center=False):
    x = train.copy()
    q = test.copy()
    mean = w @ x
    x -= mean
    # For M1-style normalization add-back of the source mean cancels it.
    if query_center:
        q -= mean
    if z:
        scale = x.std(0)
        scale[scale == 0.] = 1.
        x /= scale
        q = (q-mean)/scale
    if unit:
        for a in x, q:
            a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-15)
    n = len(x)
    k = x @ x.T
    k.flat[::n+1] += 1./(n*w)
    ab = solve(k, np.column_stack([2.*y-1., np.ones(n)]), assume_a='pos')
    bias = ab[:, 0].sum()/ab[:, 1].sum()
    beta = ab[:, 0]-ab[:, 1]*bias
    return q @ (x.T @ beta)+bias


def bridge(raw, ref, held, y, w):
    n = len(raw)
    check(raw.shape == ref.shape and raw.shape[1] == held.shape[1]
          and n == len(w) == len(y) and np.isclose(w.sum(), 1.) and (w > 0).all(),
          'bridge geometry')
    uniform = np.full(n, 1./n)
    return {
        'm1': solve_one(raw, held, y, w, False, True),
        'ref': solve_one(ref, held, y, w, False, True),
        'equal': solve_one(ref, held, y, uniform, False, True),
        'recenter': solve_one(ref, held, y, uniform, False, True, query_center=True),
        'zunit': solve_one(ref, held, y, uniform, True, True),
        'probe': solve_one(ref, held, y, uniform, True, False),
    }


def describe(draws):
    out = {key:ci(draws[key]) for key in METHODS}
    for a, b in zip(METHODS, METHODS[1:]):
        out[b+'-'+a] = ci(draws[b]-draws[a])
    return out


def run():
    os.umask(0o077)
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU')
    receipt = read(LOCAL/'aprobe.sha.json')
    audited = read(require(LOCAL/'aprobe.json', receipt['results']))['panels']
    files = read(require(INPUT/'manifest.json', MANIFEST))['files']
    folds = read(require(LOCAL/'folds/manifest.json', FOLD_PIN))['files']

    def array(k):
        return np.load(require(INPUT/k, files[k]), mmap_mode='r', allow_pickle=False)

    n = sum(seven.COUNTS[:5])
    with array('meta.npz') as meta:
        site = meta['study'][:n]
    y = array('labels.npy')[:n]
    raw = frozen()[0]['real'][0][:n].astype(float).reshape(n, -1)
    centered = array('real.npy')[:n].astype(float).reshape(n, -1)
    results, sizes = {}, {}
    with np.load(require(LOCAL/'folds/ridge.npz', RIDGE_PIN), allow_pickle=False) as scored:
        for tag in TAGS:
            with np.load(require(LOCAL/f'folds/{tag}.npz', folds[tag]), allow_pickle=False) as f:
                train, test = f['train'], f['test']
                check(set(train).isdisjoint(test) and set(train) | set(test) == set(range(n))
                      and np.all(site[test] == SITES[tag]), 'development only')
                w = _weights(site[train], f['train_y'], int(f['main']))
                scores = bridge(raw[train], centered[train], centered[test], f['train_y'], w)
            truth = y[test].astype(bool)
            draws = seven.draws(truth, SITES[tag], n=5000)
            results[tag] = {k:seven.metrics(v[None], truth, draws)[0][:, 0] for k,v in scores.items()}
            sizes[tag] = len(test)
            check(np.corrcoef(scored[tag], scores['m1'])[0,1] > .999999, 'source control drift')
            for name, endpoint in [('m1', audited[tag]['ridge']), ('probe', audited[tag]['input']['real']['auc'])]:
                np.testing.assert_allclose(ci(results[tag][name]), endpoint, atol=1e-10, rtol=0.)
    for name, keys in [('dev', TAGS), ('lung', TAGS[:3]), ('pan', TAGS[3:])]:
        results[name] = {k:np.average([results[t][k] for t in keys], axis=0,
                                       weights=[sizes[t] for t in keys]) for k in METHODS}
    out = dict(panels={k:describe(d) for k,d in results.items()}, source=receipt['results'],
               code=sha(Path(__file__)), steps=METHODS)
    print(store(LOCAL/'readout_gap_checked.json', out))


if __name__ == '__main__':
    run()
