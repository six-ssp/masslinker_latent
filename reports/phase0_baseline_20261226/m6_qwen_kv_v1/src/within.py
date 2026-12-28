"""Isolated M6 task 0. Only aggregate outputs leave this CPU analysis.

Same-study stratified CV, including the already opened POLAR baseline. Neither
these in-study fits nor their margins are inputs to the cross-site K/V pilot.
Run with PYTHONPATH=. CUDA_VISIBLE_DEVICES='' python -B <this file>.
"""
import hashlib
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits

from masslinker_latent.fm.evaluation import briefing_within as cv
from masslinker_latent.fm.evaluation import readout_v2
from masslinker_latent.fm.evaluation.spain_intake import digest, pin, put, require
from scripts import briefing_within as legacy

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
EXPORT = '193845ad94d23c23682599af2f0740d20fe85d8691d82a6ec8eabeb8dbe3ef7d'
FOLDS = 'afca568e56f38702ce6c01f610c94f62b1721261fcf200b4384156aecf67957e'
REFERENCE = '829c75a86d1228a32f20b66111f7ac8975f05c8e55982b940c634f2c6ef81b60'
METHODS = ('raw', 't2', 't2_raw', 'pathway')


def bank(panel):
    """Follow the sealed export chain to the untouched real rows only."""
    require(panel in ('seven', 'spain'), 'panel')
    store = BASE / 'fm2_audit_t235/private/stage2'
    manifest = legacy.read(store / 'export.json', EXPORT)
    protocol = legacy.read(store / 'protocol.json', manifest['protocol'])
    t2 = [m for m in protocol['posthoc'] if m['name'] == 'T2_pure_softplus_triplet']
    require(len(t2) == 1 and t2[0]['epoch'] == 38, 'not T2 at epoch 38')
    folder = store / 'T2_full' / panel
    saved = legacy.read(folder / 'features.json', manifest['index']['T2_full'][panel])
    require(saved['protocol'] == manifest['protocol'] and saved['name'] == 'T2_full',
            'export identity')
    seven = panel == 'seven'
    count = 794 if seven else 80
    file = 'pretrained.npy' if seven else 'z_real.npy'
    pin(folder / file, saved['outputs'][file])
    z = np.load(folder / file, mmap_mode='r', allow_pickle=False)
    require(z.dtype == np.float32 and z.ndim == 2 and z.shape[1] == 512 * 128
            and len(z) >= count, 'frozen T2 width')
    raw = 'export.npz' if seven else 'real.npy'
    path = BASE / 'fm2_pretrain_v1' / panel / raw
    pin(path, saved['inputs'][raw])
    if seven:
        # Do not materialize the later training-exchange arrays.
        with ZipFile(path) as f, f.open('area.npy') as stream:
            require(np.lib.format.read_magic(stream) == (1, 0), 'area header')
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            require(shape == (len(z), 8192) and not fortran and dtype == np.float64,
                    'area layout')
            x = np.frombuffer(stream.read(count * 8192 * dtype.itemsize), dtype).reshape(count, -1)
    else:
        x = np.load(path, mmap_mode='r', allow_pickle=False)[:count]
    require(x.shape == (count, 8192), 'area shape')
    return x, z[:count]


def cohorts():
    """Keep the briefing order. Verify every row by area before using T2."""
    seen_files, seen_areas = set(), set()
    for panel, fetch in (('seven', legacy.repository), ('spain', legacy.polar)):
        area_source, latent = bank(panel)
        keys, sites, groups, y, windows, paths, area = fetch(BASE.parent)
        del windows
        require(np.array_equal(area_source, area), 'area/T2 row binding')
        for name in dict.fromkeys(sites):
            i = legacy.STUDIES.index(name)
            take = np.flatnonzero(sites == name)
            require(len(take) == legacy.SIZES[i], 'study size')
            for key, row in zip(keys[take], area[take], strict=True):
                stamp = hashlib.sha256(row.tobytes()).digest()
                require(key not in seen_files and stamp not in seen_areas, 'duplicate')
                seen_files.add(key)
                seen_areas.add(stamp)
            yield (i, y[take], groups[take], legacy.intensity(area[take]),
                   latent[take], paths[take].reshape(len(take), -1))


def predict(train, y, groups, query, query_groups, seed):
    """One fold with no argument for outer test labels or target references."""
    require(not set(groups).intersection(query_groups), 'shared outer group')
    require(len(train) == len(query) == 3, 'feature layout')
    require(all(len(a) == len(y) and len(b) == len(query_groups)
                for a, b in zip(train, query)), 'alignment')
    folds = list(cv.split(y, groups, 3, seed))
    margins = []
    for cols in ((0,), (1,), (1, 0), (2,)):
        blocks = tuple(train[c] for c in cols)

        def fit(x, labels):
            sites = np.zeros(len(labels), dtype=int)
            return readout_v2.source_fit(x, labels, sites, len(sites), alpha=1.)

        # Both feature energies for the joint head are refit per inner split.
        inner = []
        for tr, val in folds:
            model = fit(tuple(b[tr] for b in blocks), y[tr])
            inner.append((model.predict(tuple(b[val] for b in blocks)), y[val]))
        scale = np.std(np.concatenate([s for s, _ in inner]), ddof=0)
        require(np.isfinite(scale) and scale > 1.e-12, 'degenerate inner margin')
        cut = cv.source_cut(inner)
        score = fit(blocks, y).predict(tuple(query[c] for c in cols))
        margins.append((score - cut) / scale)
    return np.column_stack(margins)


def evaluate(i, y, groups, raw, t2, path, draws=5000):
    seed = cv.SEED + i
    scores = np.full((len(y), len(METHODS)), np.nan)
    sizes = []
    for j, (tr, te) in enumerate(cv.split(y, groups, 5, seed)):
        require(np.isnan(scores[te]).all(), 'duplicate query')
        x = raw, t2, path
        scores[te] = predict([b[tr] for b in x], y[tr], groups[tr],
                             [b[te] for b in x], groups[te], seed + 101 + j)
        sizes.append(len(te))
    require(np.isfinite(scores).all(), 'missing predictions')
    measured = cv.statistics(y, groups, scores, 26001227 + i, draws=draws)
    for j, score in enumerate(scores.T):
        counts = confusion_matrix(y, score >= 0, labels=[1, 0]).T.ravel()
        np.testing.assert_array_equal(counts, measured[1][j])
        expect = (roc_auc_score(y, score), np.mean(y == (score >= 0)),
                  balanced_accuracy_score(y, score >= 0))
        np.testing.assert_allclose(measured[0][j, 0], expect, atol=1.e-12, rtol=0)
    return measured, dict(queries=sizes, groups=len(set(groups)), cases=int(y.sum()))


def summarize(result):
    values, _ = result
    out = dict(zip(METHODS, cv.summary(result).values(), strict=True))
    for a, b in ((1, 0), (2, 0), (2, 1)):
        diff = values[a] - values[b]
        ci = np.vstack((diff[0], np.quantile(diff[1:], [.025, .975], axis=0)))
        out[METHODS[a] + '-' + METHODS[b]] = dict(zip(('auc', 'acc', 'ba'), ci.T.tolist()))
    return out


def verify(row, old):
    for new, past in (('raw', 'intensity'), ('pathway', 'pathway')):
        for field, expected in old[past].items():
            np.testing.assert_allclose(row[new][field], expected, atol=1.e-12, rtol=0)


def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and cv.SEED == 20261227,
            'expected CPU and fixed split seed')
    os.umask(0o077)
    out = ROOT / 'private/within'
    require(not out.exists(), 'output exists')
    history = BASE / 'briefing_v1/within'
    previous = legacy.read(history / 'aggregate.json', REFERENCE)
    folds = legacy.read(history / 'folds.json', FOLDS)
    source = {Path(m.__file__).name + ':' + m.__name__: digest(m.__file__)
              for m in (cv, readout_v2, legacy)}
    source['within.py'] = digest(__file__)
    estimates, counts = {}, {}
    with threadpool_limits(limits=1):
        for job in cohorts():
            key = legacy.STUDIES[job[0]]
            require(key not in estimates, 'duplicate study')
            estimates[key], counts[key] = evaluate(*job)
            require(folds[key] == counts[key], 'historical fold mismatch')
            verify(summarize(estimates[key]), previous[key])
            print(key, 'controls verified', flush=True)
    require(counts == folds and set(estimates) == set(legacy.STUDIES), 'incomplete')
    estimates['all'] = cv.combine(list(estimates.values()))
    estimates['seven'] = cv.combine([estimates[s] for s in legacy.SEVEN])
    result = {key: summarize(v) for key, v in estimates.items()}
    for key in result:
        verify(result[key], previous[key])
    require(digest(__file__) == source['within.py'], 'driver changed')
    out.mkdir(mode=0o700)
    put(out / 'result.json', result)
    put(out / 'folds.json', counts)
    put(out / 'receipt.json', dict(source=source, export=EXPORT, reference=REFERENCE,
                                   reference_folds=FOLDS, paired_draws=5000,
                                   outputs={k: digest(out / k) for k in ('result.json', 'folds.json')}))
    print('receipt', digest(out / 'receipt.json'))


if __name__ == '__main__':
    main()
