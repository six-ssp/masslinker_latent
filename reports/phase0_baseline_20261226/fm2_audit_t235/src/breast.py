"""Four breast LODO folds, frozen Ridge only. All row-level output stays private."""
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import os
from pathlib import Path

import numpy as np

from masslinker_latent.fm2 import eval_breast as old
from masslinker_latent.fm2.eval_seven import score as ridge
from reports.phase0_baseline_20261226.fm2_triplet_v22.src import breast as prior


VIEWS = ('epoch0', 'real', 'swap0', 'swap1', 'swap2')
SIDES = ('train', 'test', 'jtrain', 'jtest')
DIFFS = (('fm', 'raw'), ('fm', 'e0'), ('fm', 'train'), ('fm', 'test'),
         ('fm_raw', 'raw'), ('fm_raw', 'e0_raw'), ('fm_raw', 'fm'),
         ('fm_raw', 'jtrain'), ('fm_raw', 'jtest'), ('e0_raw', 'raw'),
         ('fm', 'a0'), ('fm_raw', 'a0'))


def _outer(index, studies, ids, sy, raw, grams):
    """Only three sources supply labels. The same view offset acts on both blocks."""
    target = old.STUDIES[index]
    refs = old.reference_panels(ids[studies == target], index)
    values, params = {}, {}

    def store(name, table):
        values.update({name+'_'+k: v for k, v in table.items()})

    _, cut, scale, base = old.fold(studies, (raw,), (raw,), sy, target, refs)
    store('raw', base)
    params['raw'] = dict(cut=float(cut), scale=scale)
    fm, e0, gx = grams
    n = len(studies)
    for name, blocks, prefix in (
        ('fm', (fm,), ''), ('fm_raw', (fm, gx), 'j'),
        ('e0', (e0,), None), ('e0_raw', (e0, gx[:n, :n]), None),
    ):
        # ridge fits one weighted energy per block on the current fit rows only.
        # A single index vector addresses both matrices in every intervention.
        args = studies, sy, target, blocks, refs, ridge
        views, cut, scale = prior._fit(*args, swap_queries=prefix is not None)
        store(name, views[0])
        params[name] = dict(cut=cut, scale=scale)
        if prefix is not None:
            for j in old.TRIALS:
                store(f'{prefix}test{j}', views[j+1])
                (train,), c, sigma = prior._fit(*args, train_view=j+1)
                key = f'{prefix}train{j}'
                store(key, train)
                params[key] = dict(cut=c, scale=sigma)
    return values, params


def predict(studies, ids, y, raw_views, features, workers=4):
    if not np.array_equal(studies, np.repeat(old.STUDIES, old.SIZES)):
        raise ValueError('study order')
    raw, *swaps = raw_views
    if len(swaps) != 3:
        raise ValueError('three synchronized swaps required')
    grams = (prior._gram(*(features[k] for k in VIEWS[1:])),
             prior._gram(features['epoch0']), prior._gram(raw, *swaps))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(_outer, i, studies, ids,
                            {s: y[studies == s] for s in old.STUDIES if s != target},
                            raw, grams) for i, target in enumerate(old.STUDIES)]
        rows, audit = zip(*(job.result() for job in jobs))
    return ({k: np.concatenate([r[k] for r in rows]) for k in rows[0]},
            dict(zip(old.STUDIES, audit, strict=True)))


def summarize(studies, y, pred, days, workers=4, draws=5000):
    """Average the 20 panels and each trial's metrics inside every paired draw."""
    def one(i):
        at = studies == old.STUDIES[i]
        values = old.resample(y[at], {k: v[at] for k, v in pred.items()}, i,
                              days=days if i == 3 else None, draws=draws)
        for side in SIDES:
            for tag in prior.TRACKS.values():
                trials = [values.pop(f'{side}{j}_{tag}') for j in old.TRIALS]
                values[side+'_'+tag] = np.mean(trials, axis=0)
        return values

    with ThreadPoolExecutor(max_workers=workers) as pool:
        groups = dict(zip(old.STUDIES, pool.map(one, range(4)), strict=True))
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
        for k, tag in prior.TRACKS.items():
            suffix = '_'+tag
            methods = {key[:-len(suffix)]: v for key, v in table.items() if key.endswith(suffix)}
            for left, right in DIFFS:
                methods[left+'-'+right] = methods[left]-methods[right]
            result[panel][str(k)] = {
                name: {metric: triple(col) for metric, col in zip(('auc', 'acc'), scores.T)}
                for name, scores in methods.items()}
    return result


def _check_b6(stats, original):
    count = 0
    for panel, tracks in stats.items():
        for budget, row in tracks.items():
            for name, triple in row['fm_raw'].items():
                want = original[panel][budget]['fm_raw'][name]
                np.testing.assert_allclose(triple, want, rtol=0., atol=1.e-10)
                count += 3
    return count


def _pins(base, root, out, b6):
    sources = [run, prior._fit, ridge, old.fold, old.source_fit, old.source_cut,
               old.intensity, old.intensity.__globals__['encode'], old.swap_values,
               old.resample, old.dates]
    paths = {fn.__module__: Path(inspect.getfile(fn)) for fn in sources}
    files = {k: out/f'z_{k}.npy' for k in VIEWS}
    files.update({name: root/name for name in (
        'real.npy', 'swap0.npy', 'swap1.npy', 'swap2.npy', 'prediction_receipt.json',
        'frozen_margins.npz', 'export_receipt.json', 'aggregate.json')})
    files.update(labels=base/'breast/four/labels.npz', area=base/'fm2_corpus_v1/breast/area.npz')
    if b6 is not None:
        files.update(b6=b6/'result.json', b6_receipt=b6/'evaluated.json')
    return dict(code={k: prior._sha(v) for k, v in paths.items()},
                inputs={k: prior._sha(v) for k, v in files.items()}, draws=5000)


def _archive(root, x, studies):
    receipt = json.loads((root/'prediction_receipt.json').read_bytes())
    if (receipt['export'] != prior._sha(root/'export_receipt.json') or
            receipt['predictions'] != prior._sha(root/'frozen_margins.npz')):
        raise ValueError('altered reference archive')
    arrays = []
    for name in VIEWS[1:]:
        v = np.load(root/(name+'.npy'), mmap_mode='r', allow_pickle=False)
        expected = x if name == 'real' else old.exchange(x, studies, int(name[-1]))
        np.testing.assert_array_equal(v, expected)
        arrays.append(old.intensity(v))
    return arrays


def run(base, out, workers=4):
    """The outer driver verifies sealed identities and export hashes before entry."""
    base, out = Path(base), Path(out)
    root = base/'fm2_pretrain_v1/breast'
    b6 = (base/'fm2_triplet_v22/private/stage2/B6_from_A1/breast'
          if out.parent.name.startswith('B6') else None)
    if (out/'result.json').exists():
        raise FileExistsError('breast evaluation already complete')
    pins = _pins(base, root, out, b6)
    if b6 is not None and json.loads((b6/'evaluated.json').read_bytes())['result'] != pins['inputs']['b6']:
        raise ValueError('changed B6 reference')
    features = {k: np.load(out/f'z_{k}.npy', mmap_mode='r', allow_pickle=False) for k in VIEWS}
    shape = features['real'].shape
    if shape not in [(sum(old.SIZES), d) for d in (49152, 65536, 2048)] or any(
            v.shape != shape or v.dtype != np.float32 for v in features.values()):
        raise ValueError('wrong feature layout')
    pred = prior._resume(out, pins)
    x, ids, studies, y = old.clinical(base/'fm2_corpus_v1/breast/area.npz', base/'breast/four/labels.npz')
    path = out/'predictions.npz'
    if pred is None:
        raw_views = _archive(root, x, studies)
        pred, folds = predict(studies, ids, y, raw_views, features, workers)
        # The historical gate is never fit here. Copy only the archived A0 margins.
        with np.load(root/'frozen_margins.npz', allow_pickle=False) as z:
            for tag in prior.TRACKS.values():
                np.testing.assert_allclose(pred['raw_'+tag], z['raw_'+tag], rtol=0., atol=1.e-10)
                pred['a0_'+tag] = z['raw_gate_'+tag]
        if _pins(base, root, out, b6) != pins:
            raise ValueError('source drift during breast fit')
        with path.open('xb') as f:
            os.fchmod(f.fileno(), 0o600)
            np.savez_compressed(f, **pred)
            f.flush()
            os.fsync(f.fileno())
        prior._write(out/'receipt.json', dict(predictions=prior._sha(path), folds=folds, pins=pins))
    audit = Path(os.environ.get('FM2_BREAST_AUDIT', base.parent.parent/'data/audit'))
    days = old.dates(audit, y[studies == old.STUDIES[-1]])
    stats = summarize(studies, y, pred, days, workers)
    checked = prior._check_legacy(stats, json.loads((root/'aggregate.json').read_bytes()))
    matched = _check_b6(stats, json.loads((b6/'result.json').read_bytes())) if b6 is not None else 0
    if pins != _pins(base, root, out, b6) or prior._sha(path) != json.loads(
            (out/'receipt.json').read_bytes())['predictions']:
        raise ValueError('changed breast aggregation inputs')
    prior._write(out/'result.json', stats)
    print('breast historical raw/A0 checks', checked, 'B6 fusion checks', matched, flush=True)
    return stats
