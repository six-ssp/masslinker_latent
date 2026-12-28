"""Frozen ridge audit on the two previously opened Spanish panels.

The export driver pins the frozen encoder and feature files. Each intervention
uses exactly the raw area rows from which those latent rows were encoded.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from masslinker_latent.fm.evaluation import spain_statistics as stats
from masslinker_latent.fm2 import eval_spain as old


TRAIN_EXPORT = '4283edc112a7584456d93abd02a3c737a7243f438dc587b3a347ab201cd04d37'
PREVIOUS = '8aacc57df244729ef09297169b7a50499a49780e7856e2a3e30bffc70f080f1e'
MODELS = ('raw', 'e0', 'fm', 'fm_raw', 'e0_raw')
CONTROLS = ('train', 'test', 'jtrain', 'jtest')
CONTRASTS = ('fm-raw', 'fm-e0', 'fm-train', 'fm-test', 'fm_raw-raw', 'fm_raw-e0_raw',
             'fm_raw-fm', 'fm_raw-jtrain', 'fm_raw-jtest')
BANK = 794


def _feature(path, n, width=None):
    x = np.load(path, mmap_mode='r', allow_pickle=False)
    old.require(x.ndim == 2 and x.dtype == np.float32 and x.shape[1] in (2048, 49152, 65536)
                and (width is None or x.shape[1] == width)
                and (len(x) >= n if n == 4*BANK else len(x) == n),
                'incompatible frozen bank')
    return x


def _source_swaps(path, selected, area):
    """Read only the first four full-bank blocks from the signed area export.

    Later rows in this file are partial inner-fold exchanges for other tasks.
    Each Spanish source validation fold holds out an entire lung study, so
    a full within-source permutation is admissible for every retained study.
    """
    old.pin(path, TRAIN_EXPORT)
    with ZipFile(path) as archive, archive.open('area.npy') as f:
        version = np.lib.format.read_magic(f)
        old.require(version == (1, 0), 'area header version')
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        old.require(len(shape) == 2 and shape[0] >= 4*BANK and shape[1] == 8192
                    and not fortran and dtype == np.float64, 'area layout')
        for k in range(4):
            data = f.read(BANK*8192*dtype.itemsize)
            block = np.frombuffer(data, dtype=dtype).reshape(BANK, 8192)[selected]
            if not k:
                np.testing.assert_array_equal(block, area)
                continue
            np.testing.assert_array_equal(block > 0, area > 0)
            yield k-1, block


def _designs(source, query, swaps, selected, fm, init, encoded):
    """Uncentered blocks. M1 estimates both energies again inside each fit."""
    real = encoded('real')
    x, z = old.intensity(source), fm[selected]
    target = old.intensity(query('real'))
    raw = old.gram(x, target)
    random = old.gram(init[selected], encoded('epoch0'))
    deep = old.gram(z, real)
    yield 'raw', (raw,), False
    yield 'e0', (random,), False
    yield 'fm', (deep,), False
    yield 'fm_raw', (deep, raw), False
    yield 'e0_raw', (random, raw), False
    for j, area in swaps:
        # Entries [n:2n] are the untouched source validation bank in both blocks.
        train = old.gram(fm[(j+1)*BANK+selected], z, real)
        yield f'train{j}', (train,), True
        yield f'jtrain{j}', (train, old.gram(old.intensity(area), x, target)), True
        tag = f'swap{j}'
        test = old.gram(z, encoded(tag))
        yield f'test{j}', (test,), False
        yield f'jtest{j}', (test, old.gram(x, old.intensity(query(tag)))), False


def _predict(base, out, roster):
    historical = old.historical(base, roster)
    selected, y, sites, source = old.source(base, roster)
    history = base/'fm2_pretrain_v1'
    archive = history/'spain'
    for name, digest in old.read(archive/'areas.json', old.AREAS).items():
        old.pin(archive/name, digest)
    seven = out.parent/'seven'
    fm = _feature(seven/'pretrained.npy', 4*BANK)
    d = fm.shape[1]
    initial = _feature(seven/'epoch0.npy', BANK, d)

    def encoded(tag):
        return _feature(out/f'z_{tag}.npy', sum(old.PANELS.values()), d)

    def query(tag):
        return np.load(archive/f'{tag}.npy', mmap_mode='r', allow_pickle=False)

    scores = {arm: {} for arm in roster}
    calibration = {}
    gap = 0.
    swaps = _source_swaps(history/'seven/export.npz', selected, source)
    for name, grams, train_swap in _designs(source, query, swaps, selected, fm, initial, encoded):
        pred, calibration[name] = old.fit_readout(grams, y, sites, roster, training_swap=train_swap)
        for arm, table in pred.items():
            for tag, margin in table.items():
                scores[arm][name+'_'+tag] = margin
                if name == 'raw':
                    expected = historical[arm]['raw_'+tag]
                    gap = max(gap, float(np.max(np.abs(margin-expected))))
                    np.testing.assert_allclose(margin, expected, rtol=0, atol=1.e-8)
    return scores, dict(calibration=calibration, raw_max_error=gap, width=d,
                        areas=old.AREAS, development=TRAIN_EXPORT)


def _panel(y, scores, reference):
    """Score each permutation first, then average within paired bootstrap draws."""
    old.require(stats.DRAWS == 5000 and stats.SEED == 76085, 'changed bootstrap protocol')
    draws = stats._Resamples(y)
    result = {}
    for budget, tag in old.BUDGET.items():
        def series(model):
            vector = scores[model+'_'+tag]
            old.require(vector.shape == y.shape and np.isfinite(vector).all(), 'invalid margin')
            row = draws.series(vector)
            return {k: row[k] for k in stats.METRICS}

        values = {name: series(name) for name in MODELS}
        for name in CONTROLS:
            runs = [series(name+str(j)) for j in range(3)]
            values[name] = {k: np.mean([r[k] for r in runs], axis=0) for k in stats.METRICS}
        rows = {k: stats._summary(v) for k, v in values.items()}
        for contrast in CONTRASTS:
            left, right = contrast.split('-')
            rows[contrast] = stats._difference(values[left], values[right])
        original = reference['z_b_'+tag]
        for m in stats.METRICS:
            np.testing.assert_allclose([rows['raw'][m], *rows['raw']['ci'][m]],
                                       [original[m], *original['ci'][m]], rtol=0, atol=1.e-12)
        result[str(budget)] = {
            name: {k: [r[k], *r['ci'][k]] for k in ('auc', 'acc')} for name, r in rows.items()
        }
    return result


def _replay_b6(base, result):
    """Pin 6111241's aggregate receipt. Never use reference margins for fitting."""
    root = base/'fm2_triplet_v22/private/stage2'
    locked = old.read(root/'spain.json', PREVIOUS)['results']['B6_from_A1']
    previous = old.read(root/'B6_from_A1/spain/result.json', locked)
    for arm in old.PANELS:
        for k in old.BUDGET:
            for metric in ('auc', 'acc'):
                np.testing.assert_allclose(result[arm.lower()][str(k)]['fm_raw'][metric],
                                           previous[arm.lower()][str(k)]['fm_raw'][metric],
                                           rtol=0, atol=1.e-12)
    return locked


def run(base, out, workers=4):
    """Seal all new scores before joining the historical, known visit ledger."""
    base, out = Path(base), Path(out)
    path, receipt, dest = out/'frozen_scores.npz', out/'score_receipt.json', out/'result.json'
    if any(file.exists() for file in (path, receipt, dest)):
        raise FileExistsError('Spanish predictions already present')
    roster = old.baseline(base)
    predictions, audit = _predict(base, out, roster)
    with path.open('xb') as fp:
        np.savez_compressed(fp, **{arm+'_'+k: v for arm, t in predictions.items() for k, v in t.items()})
    path.chmod(0o400)
    seal = old.put(receipt, dict(**audit, scores=old.digest(path), script=old.digest(Path(__file__))))
    checks = old.read(receipt, seal)
    old.pin(path, checks['scores'])
    old.pin(Path(__file__), checks['script'])
    targets = old.known_labels(base, roster)
    previous = old.read(base/'m5_spain_v1/private/metrics.json', old.METRICS)
    with np.load(path, allow_pickle=False) as saved:
        tables = {s: {k[len(s)+1:]: saved[k] for k in saved.files if k.startswith(s+'_')}
                  for s in old.PANELS}

    def one(arm):
        return arm.lower(), _panel(targets[arm], tables[arm], previous[arm]['models'])

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(old.PANELS)))) as executor:
        result = dict(executor.map(one, old.PANELS))
    if out.parent.name.upper().startswith('B6'):
        locked = _replay_b6(base, result)
        old.put(out/'replay.json', dict(previous=locked, method='fm_raw', values=36))
    old.put(dest, result)
    return result
