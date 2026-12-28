"""Ridge only. Frozen seven-study LODO and the separate pancreatic transfer.

The caller verifies the model and its two feature digests before entry. All
per-specimen arrays and receipts stay in the private evaluation directory.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from masslinker_latent.fm.evaluation.lung_release import intensity
from masslinker_latent.fm2 import eval_seven as old
from masslinker_latent.fm2.eval_seven import (BUDGETS, COUNTS, HISTORICAL, STUDIES,
                                             describe, digest, gram, pin, require)


from reports.phase0_baseline_20261226.fm2_triplet_v22.src import seven as prior

SIDES = ('train','test','jtrain','jtest')
ARMS = ('raw','e0','fm','fm_raw','e0_raw') + tuple(s+str(i) for s in SIDES for i in range(3))
CONTRASTS = (
    ('fm','raw'), ('fm','e0'), ('fm','train'), ('fm','test'),
    ('fm_raw','raw'), ('fm_raw','e0_raw'), ('fm_raw','fm'),
    ('fm_raw','jtrain'), ('fm_raw','jtest'), ('e0_raw','raw'))
_references = prior._references
_panels = prior._panels


def _readout(tag, roster, source, blocks, features, swap):
    _, j, fold = tag
    t, q, main = roster.folds[tag]
    refs = _references(roster, j, q) if fold == 2 else None
    args = np.array([source[i] for i in t]), roster.site[t], main, refs
    result = {key: old.score(k, t, q, *args) for key, k in blocks.items()}
    # A single index is shared by both blocks. Replacing just one leaves
    # a clean path to the true measurements in the other block.
    for side in ('train','test') if fold == 2 else ('train',):
        for r in range(3):
            rows = swap[tag, side, r]
            use = np.r_[rows, q] if side == 'train' else np.r_[t, rows]
            require(len(np.unique(use)) == len(use), 'overlapping swap')
            a, b = np.arange(len(t)), np.arange(len(t), len(use))
            k = tuple(gram(x[use]) for x in features)
            result[side+str(r)] = old.score(k[:1], a, b, *args)
            result['j'+side+str(r)] = old.score(k, a, b, *args)
    return result


def _direction(k, j, roster, source, blocks, features, swap):
    required, outer, _ = roster.folds[k,j,2]
    require(set(source) == set(required) and not set(source).intersection(outer), 'wrong source')
    inner = {}
    for f in (0, 1):
        tag = k,j,f
        t, q, _ = roster.folds[tag]
        require(set(t).union(q) == set(required), 'nested source')
        y = np.asarray([source[i] for i in q], bool)
        for arm, p in _readout(tag, roster, source, blocks, features, swap).items():
            inner.setdefault(arm, []).append((p[0], y))
    cuts = {s: old.source_cut(v) for s,v in inner.items()}
    final = _readout((k,j,2), roster, source, blocks, features, swap)
    result = {}
    for arm, scores in final.items():
        key = 'fm_raw' if arm.startswith('jtest') else 'fm' if arm.startswith('test') else arm
        for b in BUDGETS:
            result[arm,b] = scores[b]-cuts[key]
    return result


def _predict(base, out, roster, workers, pins, exported):
    swap, n, archive, sha = exported
    frozen, e0 = [np.load(out/name, mmap_mode='r', allow_pickle=False)
                  for name in ('pretrained.npy', 'epoch0.npy')]
    require(frozen.dtype == e0.dtype == np.float32 and frozen.ndim == 2 and
            frozen.shape[0] == n and frozen.shape[1] in (2048, 49152, 65536) and
            e0.shape == (794, frozen.shape[1]), 'frozen dimensions')
    area = np.load(pin(base/'full7_v1/encoded/area.npy', old.LOCK['area.npy']), allow_pickle=False)
    features = frozen, prior._raw_export(archive, area, n)
    raw, fm, initial = gram(intensity(area)), gram(frozen[:794]), gram(e0)
    blocks = dict(raw=(raw,), e0=(initial,), fm=(fm,), fm_raw=(fm, raw), e0_raw=(initial, raw))
    rel = 'bin_ablation_v1/fit/private/all.npz'
    result = {(arm, b): np.full((5, 794) if not b else (5, 20, 794), np.nan)
              for b in BUDGETS for arm in ARMS}
    external = {key: [] for key in result}

    def fit_one(job):
        k, j = job
        rows = roster.folds[k, j, 2][0]
        source = old.labels(base, roster, rows)
        return _direction(k, j, roster, source, blocks, features, swap)

    with ThreadPoolExecutor(workers) as pool:
        for k in range(5):
            for j, values in enumerate(pool.map(fit_one, [(k, j) for j in range(7)])):
                require(values.keys() == result.keys(), 'missing readout arm')
                q = roster.groups[j]
                for name, val in values.items():
                    result[name][k][..., q] = val[..., :len(q)]
                    if j in (3, 4):
                        external[name].append(val[..., len(q):])
            print('seven: completed roster', k+1, flush=True)
    for name, values in result.items():
        two = np.stack(external[name])
        require(len(two) == 10, 'pancreas direction count')
        values[..., roster.groups[-1]] = (two[::2]+two[1::2])*.5
        require(np.isfinite(values).all(), 'missing predictions')
    errors = {}
    with np.load(pin(base/rel, HISTORICAL[rel]), allow_pickle=False) as control:
        for b, suffix in BUDGETS.items():
            actual, expected = result['raw', b], control['full_int_'+suffix]
            np.testing.assert_allclose(actual, expected, atol=1.e-8, rtol=0)
            np.testing.assert_array_equal(actual >= 0, expected >= 0)
            errors[str(b)] = float(np.abs(actual-expected).max())
    require(all(digest(out/k) == v for k, v in pins.items()), 'features changed')
    path = out/'margins.npz'
    with path.open('xb') as f:
        np.savez(f, **{f'{key}_{b}': v for (key, b), v in result.items()})
    seal = dict(features=pins, margins=digest(path), replay_max=errors, exported=sha)
    with (out/'predictions.json').open('x') as f:
        json.dump(seal, f, sort_keys=True, allow_nan=False)
    return seal


def summarize(roster, target, pred):
    """Average panel metrics rather than pooling scores or studies' patients."""
    table = {name: {} for name in _panels()}
    for b in BUDGETS:
        draws, fold = {}, {}
        for j, q in enumerate(roster.groups):
            y = np.asarray(target[q], bool)
            weights = old.draws(y, j)
            for arm in ARMS:
                draws[j, arm], fold[j, arm] = old.metrics(pred[arm, b][..., q], y, weights)
            for side in SIDES:
                for d in (draws, fold):
                    d[j, side] = np.mean([d[j, side+str(i)] for i in range(3)], axis=0)
        for site, (members, weights) in _panels().items():
            boot = {k: np.average([draws[j, k] for j in members], weights=weights, axis=0)
                    for k in ARMS+SIDES}
            rows = {k: describe(v) for k, v in boot.items()}
            for arm, ref in CONTRASTS:
                diff = describe(boot[arm]-boot[ref])
                hit = [np.all(fold[j, arm]-fold[j, ref] > 1.e-12, axis=1) for j in members]
                diff.update(stable=int(np.all(hit, axis=1).sum()), wins=int(np.sum(hit)))
                rows[arm+'-'+ref] = diff
            table[site][str(b)] = rows
    table['hz'] = table[STUDIES[-1]]
    return table


def _verify_controls(base, table):
    archived = 'm2_lockin_v1/stats/results/means.csv'
    checked = 0
    with pin(base/archived, HISTORICAL[archived]).open(encoding='utf-8-sig', newline='') as f:
        for record in csv.DictReader(f):
            for b, tail in BUDGETS.items():
                for method, prefix in (('raw', 'full_int_'),):
                    if record['method'] != prefix+tail:
                        continue
                    row = table[record['group']][str(b)][method]
                    for key, src in (('auc', 'auc'), ('acc', 'acc'),
                                     ('ba', 'balanced_acc'), ('positive', 'positive_rate')):
                        old_values = [float(record[src+s]) for s in ('', '_low', '_high')]
                        np.testing.assert_allclose(row[key], old_values, rtol=0, atol=1.e-10)
                    checked += 1
    require(checked == 27, 'control replay count')


def run(base, out, workers=4):
    """Only the sealed Phase 2 caller may provide frozen readout inputs."""
    base, out = Path(base).resolve(), Path(out).resolve()
    require(out.is_relative_to(base/'fm2_audit_t235') and 1 <= workers <= 7, 'output or workers')
    roster = old.load_roster(base)
    _, swap, n = old.swap_index(roster)
    historical = base/'fm2_pretrain_v1/seven'
    inp = json.loads((historical/'export.json').read_bytes())
    archive = pin(historical/'export.npz', inp['export'])
    require(inp['inputs'] == old.LOCK and inp['n'] == n, 'export contract')
    pins = {name: digest(out/name) for name in ('pretrained.npy', 'epoch0.npy')}
    receipt = out/'predictions.json'
    if receipt.exists():
        seal = json.loads(receipt.read_bytes())
        require(seal['features'] == pins and seal['exported'] == inp['export'], 'stale predictions')
    else:
        exported = swap, n, archive, inp['export']
        seal = _predict(base, out, roster, workers, pins, exported)
    with np.load(pin(out/'margins.npz', seal['margins']), allow_pickle=False) as f:
        pred = {(arm, b): f[f'{arm}_{b}'] for arm in ARMS for b in BUDGETS}
    # Final outcomes are projected only after every arm's margins are fixed.
    target = old.labels(base, roster, np.arange(693))
    target.update(old.labels(base, roster, np.arange(693, 794), hz=True))
    table = summarize(roster, np.asarray([target[i] for i in range(794)]), pred)
    _verify_controls(base, table)
    if out.parent.name == 'B6':
        root = base/'fm2_triplet_v22/private/stage2'
        record = pin(root/'seven.json', 'c470a18a848a27033603d570a46f74ca670a35c42a78ba051f355eea179e995d')
        name = 'B6_from_A1'
        path = pin(root/name/'seven/result.json', json.loads(record.read_bytes())['results'][name])
        prev = json.loads(path.read_bytes())
        for s, rows in table.items():
            for b, methods in rows.items():
                for k in ('e0','fm','fm_raw','train','test'):
                    for metric in ('auc','acc','ba','positive'):
                        np.testing.assert_allclose(methods[k][metric], prev[s][b][k][metric],
                                                   atol=1.e-10, rtol=0.)
        print('B6 archive replay OK', flush=True)
    path = out/'result.json'
    if path.exists():
        require(json.loads(path.read_text()) == table, 'result drift')
    else:
        with path.open('x') as f:
            json.dump(table, f, allow_nan=False, sort_keys=True)
    return table
