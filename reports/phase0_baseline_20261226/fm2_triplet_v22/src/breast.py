"""Phase 2 only. Four locked breast LODO folds with source-only calibration.

The outer driver authenticates the sealed feature exports before calling run.
Calendar metadata is opened only after the margins have been frozen.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np

from masslinker_latent.fm2 import eval_breast as old
from masslinker_latent.fm2.eval_seven import score as ridge


TRACKS = {0: 'single', 5: 'ref5', 10: 'ref10'}
SIDES = ('train', 'test', 'htrain', 'htest', 'hraw_train', 'hraw_test')
DIFFS = (
    ('fm', 'raw'), ('fm', 'e0'), ('fm_gate', 'a0'), ('fm_gate', 'fm'),
    ('fm_raw', 'raw'), ('fm_raw', 'fm'), ('fm', 'train'), ('fm', 'test'),
    ('hfm', 'raw'), ('hfm', 'hraw'), ('hfm', 'he0'), ('hfm', 'fm'),
    ('hfm', 'htrain'), ('hfm', 'htest'), ('hraw', 'raw'),
    ('hraw', 'hraw_train'), ('hraw', 'hraw_test'),
)


def _gram(*views):
    """Plain uncentered products. Every learned transform is inside the source fold."""
    n, d = views[0].shape
    if any(v.shape != (n, d) for v in views):
        raise ValueError('unaligned feature views')
    matrix = np.zeros((len(views)*n,)*2)
    for a in range(0, d, 4096):
        block = np.concatenate([v[:, a:a+4096] for v in views]).astype(np.float64, copy=False)
        matrix += block @ block.T
    if not np.isfinite(matrix).all():
        raise ValueError('non-finite features')
    return matrix


def _fit(studies, sy, target, grams, refs, scorer, train_view=0, swap_queries=False):
    """A view offset of 0 is real. Offsets 1–3 are the pre-registered same-bin trials."""
    if (target not in old.STUDIES or set(sy) != set(old.STUDIES)-{target}
            or set(studies) != set(old.STUDIES)):
        raise ValueError('only three source studies may supply labels')
    if train_view not in range(4) or (train_view and swap_queries):
        raise ValueError('one intervention side at a time')
    n = len(studies)
    at = {s: np.flatnonzero(studies == s) for s in old.STUDIES}
    if any(sy[s].shape != at[s].shape for s in sy):
        raise ValueError('source alignment')

    def predict(held):
        sources = [s for s in old.STUDIES if s != held and s != target]
        t = np.concatenate([at[s] for s in sources])
        labels = np.concatenate([sy[s] for s in sources])
        q = at[held]
        panels = refs if held == target else None
        # One unchanged source fit and cut for the real view and its three
        # prediction interventions. Panels stay strictly within each query view.
        if held == target and swap_queries:
            panels = np.concatenate([refs + v*len(q) for v in range(4)], axis=1)
            q = np.concatenate([q + v*n for v in range(4)])
        return scorer(grams, t+train_view*n, q, labels, studies[t], len(t), panels)

    inner = [(predict(s)[0], sy[s]) for s in old.STUDIES if s != target]
    cut = old.source_cut(inner)
    scale = float(np.std(np.concatenate([p for p, _ in inner])))
    if not np.isfinite(scale) or scale <= 1.e-12:
        raise ValueError('collapsed inner scores')
    pred = predict(target)
    views = [{} for _ in range(4 if swap_queries else 1)]
    for k, tag in TRACKS.items():
        x = pred[k].T-cut
        for view, val in zip(views, np.split(x, len(views)), strict=True):
            view[tag] = val
    return views, float(cut), scale


def _outer(index, studies, ids, sy, raw, gate, grams, triplet):
    target = old.STUDIES[index]
    te = studies == target
    refs = old.reference_panels(ids[te], index)
    vals, params = {}, {}

    def store(name, scores):
        for key, v in scores.items():
            vals[name+'_'+key] = v

    # Re-execute the historical primal path for the numerical audit of raw and A0.
    _, cut, scale, base = old.fold(studies, (raw,), (raw,), sy, target, refs)
    store('raw', base)
    store('a0', old.combine(base, scale, gate[te]))
    params['raw'] = dict(cut=float(cut), scale=scale)
    fm, g0, gx = grams
    n = len(studies)
    for name, blocks, scorer, prefix in (
        ('fm', (fm,), ridge, ''), ('e0', (g0,), ridge, None),
        ('fm_raw', (fm[:n, :n], gx[:n, :n]), ridge, None),
        ('hfm', (fm,), triplet, 'h'), ('hraw', (gx,), triplet, 'hraw_'),
        ('he0', (g0,), triplet, None),
    ):
        args = studies, sy, target, blocks, refs, scorer
        views, cut, scale = _fit(*args, swap_queries=prefix is not None)
        store(name, views[0])
        params[name] = dict(cut=cut, scale=scale)
        if name == 'fm':
            store('fm_gate', old.combine(views[0], scale, gate[te]))
        if prefix is not None:
            for j in old.TRIALS:
                store(f'{prefix}test{j}', views[j+1])
                (train,), c, sigma = _fit(*args, train_view=j+1)
                key = f'{prefix}train{j}'
                store(key, train)
                params[key] = dict(cut=c, scale=sigma)
    return vals, params


def predict(studies, ids, y, x, features, gate, triplet, workers):
    if not np.array_equal(studies, np.repeat(old.STUDIES, old.SIZES)):
        raise ValueError('study order')
    raw = old.intensity(x)
    swaps = [old.intensity(old.exchange(x, studies, j)) for j in old.TRIALS]
    grams = (_gram(features['real'], *(features[f'swap{j}'] for j in old.TRIALS)),
             _gram(features['epoch0']), _gram(raw, *swaps))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(_outer, i, studies, ids,
                            {s: y[studies == s] for s in old.STUDIES if s != target},
                            raw, gate, grams, triplet) for i, target in enumerate(old.STUDIES)]
        rows, audit = zip(*(job.result() for job in jobs))
    return ({k: np.concatenate([r[k] for r in rows]) for k in rows[0]},
            dict(zip(old.STUDIES, audit, strict=True)))


def summarize(studies, y, pred, days, workers=4, draws=5000):
    """Average panel and intervention metrics inside each paired bootstrap draw."""
    def site(i):
        at = studies == old.STUDIES[i]
        data = old.resample(y[at], {k: v[at] for k, v in pred.items()}, i,
                            days=days if i == 3 else None, draws=draws)
        for side in SIDES:
            for tag in TRACKS.values():
                data[side+'_'+tag] = np.mean([data.pop(f'{side}{j}_{tag}') for j in old.TRIALS], axis=0)
        return data

    with ThreadPoolExecutor(max_workers=workers) as pool:
        groups = dict(zip(old.STUDIES, pool.map(site, range(4)), strict=True))
    for name, count, weights in [('breast', 4, old.SIZES), ('breast_macro', 4, None),
                                 ('breast_clean', 3, None)]:
        groups[name] = {
            k: np.average([groups[s][k][:, :2] for s in old.STUDIES[:count]], axis=0, weights=weights)
            for k in groups[old.STUDIES[0]]}
    for i, name in enumerate(('breast_day', 'breast_other_day'), 4):
        groups[name] = {k: v[:, i:i+1] for k, v in groups[old.STUDIES[-1]].items()}

    def triple(values):
        ci = old.interval(values)
        return [float(ci[k]) for k in ('value', 'low', 'high')]

    result = {}
    for panel, table in groups.items():
        result[panel] = {}
        for k, tag in TRACKS.items():
            suffix = '_'+tag
            methods = {key[:-len(suffix)]: v for key, v in table.items() if key.endswith(suffix)}
            for left, right in DIFFS:
                methods[left+'-'+right] = methods[left]-methods[right]
            result[panel][str(k)] = {
                name: {metric: triple(col) for metric, col in zip(('auc', 'acc'), scores.T)}
                for name, scores in methods.items()}
    return result


def _check_legacy(stats, data):
    """Check the point and both paired bounds against the previous four-study report."""
    panels = {s: s for s in old.STUDIES}
    panels.update(breast='weighted', breast_macro='macro',
                  breast_day=old.STUDIES[-1], breast_other_day=old.STUDIES[-1])
    checked = 0
    for panel, previous in panels.items():
        for k, tag in TRACKS.items():
            for name, prefix in [('raw', 'raw'), ('a0', 'raw_gate')]:
                for metric, triple in stats[panel][str(k)][name].items():
                    field = {'breast_day': 'same_day', 'breast_other_day': 'other_day'}.get(panel, metric)
                    prior = data[previous][prefix+'_'+tag][field]
                    expected = [prior[x] for x in ('value', 'low', 'high')]
                    np.testing.assert_allclose(triple, expected, rtol=0, atol=1.e-10)
                    checked += 3
    return checked


def _historical(root, ids, x, studies):
    receipt = json.loads((root/'prediction_receipt.json').read_bytes())
    gate_digest = json.loads((root/'gate_audit.json').read_bytes())['gate']
    if gate_digest != old.digest(root/'gate.npz') or gate_digest != receipt['gate']:
        raise ValueError('changed gate')
    if (receipt['export'] != old.digest(root/'export_receipt.json') or
            receipt['predictions'] != old.digest(root/'frozen_margins.npz')):
        raise ValueError('changed historical outputs')
    with np.load(root/'gate.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'], ids)
        if str(z['frozen']) != old.digest(root.parent/'run/frozen.json'):
            raise ValueError('gate provenance')
        gate = z['gate']
    for name in ['real', 'swap0', 'swap1', 'swap2']:
        view = np.load(root/(name+'.npy'), mmap_mode='r', allow_pickle=False)
        expected = x if name == 'real' else old.exchange(x, studies, int(name[-1]))
        np.testing.assert_array_equal(view, expected)
    return gate


def _sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _pins(base, root, out, triplet):
    """Bind exact model exports, source code and historical receipts. No row keys."""
    sources = [run, triplet, ridge, old.fold, old.source_fit, old.source_cut,
               old.intensity, old.intensity.__globals__['encode'], old.swap_values,
               old.resample, old.dates]
    code = {fn.__module__: Path(inspect.getfile(fn)) for fn in sources}
    files = {f'z_{k}': out/f'z_{k}.npy' for k in ('epoch0', 'real', 'swap0', 'swap1', 'swap2')}
    files.update({name: root/name for name in (
        'real.npy', 'swap0.npy', 'swap1.npy', 'swap2.npy', 'gate.npz', 'gate_audit.json',
        'prediction_receipt.json', 'frozen_margins.npz', 'export_receipt.json', 'aggregate.json')})
    files.update(manifest=root.parent/'run/frozen.json', labels=base/'breast/four/labels.npz',
                 area=base/'fm2_corpus_v1/breast/area.npz')
    return dict(code={k: _sha(v) for k, v in code.items()},
                inputs={k: _sha(v) for k, v in files.items()}, draws=5000)


def _resume(out, pins):
    path, record = out/'predictions.npz', out/'receipt.json'
    if not record.exists() and not path.exists():
        return None
    if not (record.is_file() and path.is_file()):
        raise ValueError('incomplete breast prediction seal')
    saved = json.loads(record.read_bytes())
    if saved.get('pins') != pins or saved.get('predictions') != _sha(path):
        raise ValueError('changed breast prediction inputs, source or margins')
    with np.load(path, allow_pickle=False) as values:
        return dict(values)


def _write(path, value):
    tmp = path.with_suffix('.pending')
    with tmp.open('w') as f:
        os.fchmod(f.fileno(), 0o600)
        json.dump(value, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, path)
    tmp.unlink()


def run(base, out, workers=4):
    """Called only after selection and feature-export verification by the outer driver."""
    from .head import score as triplet

    base, out = Path(base), Path(out)
    root = base/'fm2_pretrain_v1/breast'
    dest = out/'predictions.npz'
    if (out/'result.json').exists():
        raise FileExistsError('breast evaluation already complete')
    pins = _pins(base, root, out, triplet)
    pred = _resume(out, pins)
    features = {k: np.load(out/f'z_{k}.npy', mmap_mode='r', allow_pickle=False)
                for k in ('epoch0', 'real', 'swap0', 'swap1', 'swap2')}
    shape = features['real'].shape
    if shape not in [(sum(old.SIZES), d) for d in (49152, 65536)] or any(
            v.shape != shape or v.dtype != np.float32 for v in features.values()):
        raise ValueError('wrong feature layout')
    x, ids, studies, y = old.clinical(base/'fm2_corpus_v1/breast/area.npz', base/'breast/four/labels.npz')
    gate = _historical(root, ids, x, studies)
    fresh = pred is None
    if fresh:
        pred, folds = predict(studies, ids, y, x, features, gate, triplet, workers)
    with np.load(root/'frozen_margins.npz', allow_pickle=False) as prior:
        for tag in TRACKS.values():
            for method, previous in [('raw', 'raw'), ('a0', 'raw_gate')]:
                np.testing.assert_allclose(pred[method+'_'+tag], prior[previous+'_'+tag],
                                           rtol=0, atol=1.e-10)
    if fresh:
        if pins != _pins(base, root, out, triplet):
            raise ValueError('source drift during breast fitting')
        with dest.open('xb') as f:
            os.fchmod(f.fileno(), 0o600)
            np.savez_compressed(f, **pred)
            f.flush()
            os.fsync(f.fileno())
        _write(out/'receipt.json', dict(predictions=_sha(dest), folds=folds, pins=pins))
    audit = Path(os.environ.get('FM2_BREAST_AUDIT', base.parent.parent/'data/audit'))
    days = old.dates(audit, y[studies == old.STUDIES[-1]])
    stats = summarize(studies, y, pred, days, workers)
    count = _check_legacy(stats, json.loads((root/'aggregate.json').read_bytes()))
    if pins != _pins(base, root, out, triplet) or _sha(dest) != json.loads(
            (out/'receipt.json').read_bytes())['predictions']:
        raise ValueError('source drift during breast aggregation')
    _write(out/'result.json', stats)
    print('breast matched historical raw/A0 entries', count, flush=True)
    return stats
