"""Two known Spanish panels, scored once per frozen encoder.

The caller verifies the encoder and feature receipts before calling run().
Use the historical three-lung source folds and panel-local reference lists.
All new margins are sealed before joining the previously documented visits.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from masslinker_latent.fm.evaluation import spain_statistics as stats
from masslinker_latent.fm2 import eval_spain as old


MODELS = ('raw', 'e0', 'fm', 'fm_raw', 'a0', 'fm_gate', 'hfm', 'hraw', 'he0')
CONTROLS = ('train', 'test', 'htrain', 'htest', 'hraw_train', 'hraw_test')
CONTRASTS = ('fm-raw', 'fm-e0', 'fm_gate-a0', 'fm-train', 'fm-test',
             'hfm-raw', 'hfm-hraw', 'hfm-he0', 'hfm-fm', 'hfm-htrain',
             'hfm-htest', 'hraw-raw', 'hraw-hraw_train', 'hraw-hraw_test')


def _head_fit(grams, y, sites, roster, scorer, training_swap=False, workers=1):
    """Same calibration, OOF scale and reference reduction as old.fit_readout.

    During a training intervention the first bank is altered. The validation
    bank at offset n contains unmodified rows indexed in the same order.
    """
    n = len(sites)
    offset = n if training_swap else 0
    rows = n+offset+sum(map(len, roster.values()))
    old.require(len(grams) == 1 and grams[0].shape == (rows, rows) and len(y) == n,
                'head Gram layout')
    ordered = np.repeat(old.SITES, [np.count_nonzero(sites == s) for s in old.SITES])
    old.require(set(sites) == set(old.SITES) and np.array_equal(sites, ordered),
                'source role order')
    primary = int(np.isin(sites, old.SITES[:3]).sum())
    jobs = []
    for held in old.SITES[:3]:
        fit, q = np.flatnonzero(sites != held), np.flatnonzero(sites == held)
        jobs.append((fit, q+offset, primary-len(q), None))
    start = n+offset
    for keys in roster.values():
        jobs.append((np.arange(n), np.arange(start, start+len(keys)), primary, old.refs(keys)))
        start += len(keys)

    def predict(job):
        fit, q, main, refs = job
        return scorer(grams, fit, q, y[fit], sites[fit], main, refs)

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as pool:
        predictions = list(pool.map(predict, jobs))
    inner = [(predictions[i][0], y[jobs[i][1]-offset]) for i in range(3)]
    cut = old.source_cut(inner)
    sd = float(np.concatenate([x for x, _ in inner]).std())
    old.require(np.isfinite(sd) and sd > 1.e-12, 'collapsed head calibration')
    result = {}
    for (arm, keys), scores in zip(roster.items(), predictions[3:], strict=True):
        panel = result[arm] = {}
        for budget, tag in old.BUDGET.items():
            value = scores[budget]
            shape = (20, len(keys)) if budget else (len(keys),)
            old.require(value.shape == shape and np.isfinite(value).all(), 'head margins')
            margin = (value-cut)/sd
            panel[tag] = margin.mean(0) if budget else margin
    return result, dict(cut=cut, sd=sd)


def _swap_training(src, sites, trial):
    """Mirror eval_seven.export, resetting the RNG for each original site block."""
    replacement = np.empty_like(src)
    for site in old.SITES:
        rows = np.flatnonzero(sites == site)
        replacement[rows] = old.swap(src[rows], trial)
    return replacement


def _predict(base, out, roster, scorer, workers=1):
    historical = old.historical(base, roster)
    selected, y, sites, area = old.source(base, roster)
    old.require(all((np.diff(selected[sites == s]) > 0).all() for s in old.SITES),
                'source exchange order')
    archive = base/'fm2_pretrain_v1/spain'
    for name, digest in old.read(archive/'areas.json', old.AREAS).items():
        old.pin(archive/name, digest)
    n_query = sum(old.PANELS.values())
    seven = out.parent/'seven'

    def feature(path, n, width=None):
        x = np.load(path, mmap_mode='r', allow_pickle=False)
        old.require(x.ndim == 2 and x.dtype == np.float32 and x.shape[1] in (49152, 65536)
                    and (width is None or x.shape[1] == width)
                    and (len(x) == n if n == n_query else len(x) >= n),
                    'incompatible frozen bank')
        return x

    fm = feature(seven/'pretrained.npy', 4*794)
    d = fm.shape[1]

    def query(tag):
        return feature(out/('z_'+tag+'.npy'), n_query, d)

    clean = query('real')
    train_z = fm[selected]
    train_x = old.intensity(area)
    test_x = old.intensity(np.load(archive/'real.npy', allow_pickle=False))
    output = {arm: {} for arm in roster}
    cal = {}
    gap = 0.

    def fit(name, grams, *, swapped=False):
        nonlocal gap
        if name.startswith('h'):
            pred, cal[name] = _head_fit(grams, y, sites, roster, scorer, swapped, workers)
        else:
            pred, cal[name] = old.fit_readout(grams, y, sites, roster, training_swap=swapped)
        for arm, table in pred.items():
            for tag, margin in table.items():
                output[arm][name+'_'+tag] = margin
                if name == 'raw':
                    target = historical[arm]['raw_'+tag]
                    gap = max(gap, float(np.max(np.abs(margin-target))))
                    np.testing.assert_allclose(margin, target, rtol=0, atol=1.e-8)
                    output[arm]['a0_'+tag] = historical[arm]['a0_'+tag]
                if name == 'fm':
                    output[arm]['fm_gate_'+tag] = .5*(margin+historical[arm]['gate'])

    raw = old.gram(train_x, test_x)
    fit('raw', (raw,))
    fit('hraw', (raw,))
    e0 = old.gram(feature(seven/'epoch0.npy', 794, d)[selected], query('epoch0'))
    fit('e0', (e0,))
    fit('he0', (e0,))
    deep = old.gram(train_z, clean)
    fit('fm', (deep,))
    fit('hfm', (deep,))
    fit('fm_raw', (deep, raw))
    for j in range(3):
        bank = old.gram(fm[(j+1)*794+selected], train_z, clean)
        fit(f'train{j}', (bank,), swapped=True)
        fit(f'htrain{j}', (bank,), swapped=True)
        bank = old.gram(train_z, query(f'swap{j}'))
        fit(f'test{j}', (bank,))
        fit(f'htest{j}', (bank,))
        swapped = old.intensity(_swap_training(area, sites, j))
        fit(f'hraw_train{j}', (old.gram(swapped, train_x, test_x),), swapped=True)
        replaced = old.intensity(np.load(archive/f'swap{j}.npy', allow_pickle=False))
        fit(f'hraw_test{j}', (old.gram(train_x, replaced),))
    return output, dict(calibration=cal, raw_max_error=gap, width=d)


def _panel(y, scores, reference):
    """Average the three intervention metrics inside each of 5000 paired draws."""
    old.require(stats.DRAWS == 5000 and stats.SEED == 76085, 'changed M5 bootstrap')
    draws = stats._Resamples(y)
    result = {}
    for budget, tag in old.BUDGET.items():
        def series(model):
            vector = scores[model+'_'+tag]
            old.require(vector.shape == y.shape and np.isfinite(vector).all(), 'invalid margin')
            v = draws.series(vector)
            return {k: v[k] for k in stats.METRICS}

        values = {name: series(name) for name in MODELS}
        for name in CONTROLS:
            runs = [series(name+str(j)) for j in range(3)]
            values[name] = {k: np.mean([r[k] for r in runs], axis=0) for k in stats.METRICS}
        rows = {k: stats._summary(v) for k, v in values.items()}
        for contrast in CONTRASTS:
            left, right = contrast.split('-')
            rows[contrast] = stats._difference(values[left], values[right])
        for model, key in [('raw', 'z_b_'), ('a0', 'a0_')]:
            expected = reference[key+tag]
            for m in stats.METRICS:
                np.testing.assert_allclose([rows[model][m], *rows[model]['ci'][m]],
                                           [expected[m], *expected['ci'][m]], rtol=0, atol=1.e-12)
        result[str(budget)] = {
            name: {k: [r[k], *r['ci'][k]] for k in ('auc', 'acc')} for name, r in rows.items()
        }
    return result


def run(base, out, workers=4):
    """Run one registered frozen model. All inputs and outputs stay private."""
    from . import head
    base, out = Path(base), Path(out)
    path, receipt, dest = out/'frozen_scores.npz', out/'score_receipt.json', out/'result.json'
    if any(file.exists() for file in (path, receipt, dest)):
        raise FileExistsError('Spanish predictions already present')
    roster = old.baseline(base)
    predictions, audit = _predict(base, out, roster, head.score, workers)
    with path.open('xb') as fp:
        np.savez_compressed(fp, **{arm+'_'+k: v for arm, t in predictions.items() for k, v in t.items()})
    path.chmod(0o400)
    seal = old.put(receipt, dict(**audit, scores=old.digest(path), script=old.digest(Path(__file__)),
                                head=old.digest(Path(head.__file__))))
    checks = old.read(receipt, seal)
    old.pin(path, checks['scores'])
    old.pin(Path(__file__), checks['script'])
    old.pin(Path(head.__file__), checks['head'])
    targets = old.known_labels(base, roster)
    previous = old.read(base/'m5_spain_v1/private/metrics.json', old.METRICS)
    with np.load(path, allow_pickle=False) as saved:
        tables = {s: {k[len(s)+1:]: saved[k] for k in saved.files if k.startswith(s+'_')}
                  for s in old.PANELS}

    def one(arm):
        return arm.lower(), _panel(targets[arm], tables[arm], previous[arm]['models'])

    # Resampling is independent across extracts.
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(old.PANELS)))) as executor:
        result = dict(executor.map(one, old.PANELS))
    old.put(dest, result)
    return result
