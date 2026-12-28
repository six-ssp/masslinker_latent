"""Phase 2 only. Frozen seven-study LODO and the separate pancreatic transfer.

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


SIDES = ('train', 'test', 'htrain', 'htest', 'hraw_train', 'hraw_test')
ARMS = old.TRUE + ('hfm', 'hraw', 'he0') + tuple(s+str(i) for s in SIDES for i in range(3))
CONTRASTS = (
    ('fm', 'raw'), ('fm', 'e0'), ('fm', 'a0'), ('fm_gate', 'a0'), ('fm_gate', 'fm'),
    ('fm_raw', 'fm'), ('fm_raw', 'raw'), ('fm_raw', 'e0'), ('fm', 'train'), ('fm', 'test'),
    ('hfm', 'raw'), ('hfm', 'hraw'), ('hfm', 'he0'), ('hfm', 'fm'), ('hfm', 'a0'),
    ('hfm', 'htrain'), ('hfm', 'htest'), ('hraw', 'raw'), ('hraw', 'hraw_train'),
    ('hraw', 'hraw_test'),
)
# Reuse only the model-independent raw triplet predictions in this process.
_RAW_HEAD = {}


def _references(roster, j, q):
    refs = roster.refs[j]
    if j in (3, 4):
        refs = np.concatenate([refs, roster.refs[-1]+len(roster.groups[j])], axis=1)
        require(np.array_equal(q, np.r_[roster.groups[j], roster.groups[-1]]), 'reference order')
    require(np.all(roster.site[q][refs] == roster.site[q][None, :, None]), 'wrong panel site')
    return refs


def _batched_queries(features, t, queries, refs, args, supervised):
    """One head fit for the real test query and all three test corruptions.

    Panels never leave their own block. No query can contribute to a refit or
    a threshold. Return individual Grams' index ranges for the ridge controls.
    """
    n = len(queries[0])
    require(len(queries) == 4 and all(len(q) == n for q in queries), 'query blocks')
    use = np.concatenate([t, *queries])
    require(len(np.unique(use)) == len(use), 'overlapping test perturbation')
    kt = np.arange(len(t))
    kq = np.arange(len(t), len(use))
    joined_refs = np.concatenate([refs + i*n for i in range(4)], axis=1)
    matrix = gram(features[use])
    joined = supervised((matrix,), kt, kq, *args, joined_refs)
    return (matrix, kt, kq.reshape(4, n),
            [{b: joined[b][..., i*n:(i+1)*n] for b in BUDGETS} for i in range(4)])


def _readout(tag, roster, source, blocks, features, swap, supervised):
    _, j, fold = tag
    t, q, main = roster.folds[tag]
    args = np.array([source[i] for i in t]), roster.site[t], main
    refs = _references(roster, j, q) if fold == 2 else None
    result = {arm: old.score(kernel, t, q, *args, refs) for arm, kernel in blocks.items()}
    result['he0'] = supervised(blocks['e0'], t, q, *args, refs)
    for name, x in features.items():
        prefix = 'h' if name == 'fm' else 'hraw_'
        if fold == 2:
            queries = [q] + [swap[tag, 'test', r] for r in range(3)]
            g, a, qs, values = _batched_queries(x, t, queries, refs, args, supervised)
            result['h'+name] = values[0]
            for r in range(3):
                result[prefix+'test'+str(r)] = values[r+1]
                if name == 'fm':
                    result['test'+str(r)] = old.score((g,), a, qs[r+1], *args, refs)
            del g
        else:
            result['h'+name] = supervised(blocks[name], t, q, *args)
        # Training perturbations include their own pair of source cut fits.
        for r in range(3):
            use = np.r_[swap[tag, 'train', r], q]
            require(len(np.unique(use)) == len(use), 'overlapping training perturbation')
            a, b = np.arange(len(t)), np.arange(len(t), len(use))
            kernel = (gram(x[use]),)
            result[prefix+'train'+str(r)] = supervised(kernel, a, b, *args, refs)
            if name == 'fm':
                result['train'+str(r)] = old.score(kernel, a, b, *args, refs)
    return result


def _cut_key(arm):
    for p, unmodified in [('test', 'fm'), ('htest', 'hfm'), ('hraw_test', 'hraw')]:
        if arm.startswith(p):
            return unmodified
    return arm


def _direction(k, j, roster, source, blocks, features, swap, gate, cfg, supervised):
    name = f'{k}_{STUDIES[j]}'
    inner = {}
    required, outer, _ = roster.folds[k, j, 2]
    require(set(source) == set(required) and not set(source).intersection(outer), 'source projection')
    for fold in (0, 1):
        tag = k, j, fold
        t, q, _ = roster.folds[tag]
        require(set(t).union(q) == set(required), 'nested fold')
        pred = _readout(tag, roster, source, blocks, features, swap, supervised)
        y = np.asarray([source[i] for i in q], bool)
        for key, scores in pred.items():
            inner.setdefault(key, []).append((scores[0], y))
    cuts = {m: old.source_cut(pairs) for m, pairs in inner.items()}
    sd = {m: float(np.std(np.concatenate([v for v, _ in pairs]))) for m, pairs in inner.items()}
    gate_sd = np.std(np.r_[gate[name+'_0'], gate[name+'_1']])
    require(min(gate_sd, sd['raw'], sd['fm']) > 1.e-12, 'degenerate score')
    np.testing.assert_allclose([cfg[name]['sd_gate'], cfg[name]['sd_bin'], cfg[name]['cut_b']],
                               [gate_sd, sd['raw'], cuts['raw']], rtol=1e-10, atol=1e-10)
    zg = gate[name+'_2']/gate_sd
    final = _readout((k, j, 2), roster, source, blocks, features, swap, supervised)
    result = {}
    for b in BUDGETS:
        for m, d in final.items():
            result[m, b] = d[b] - cuts[_cut_key(m)]
        result['a0', b] = .5 * (result['raw', b]/sd['raw'] + zg)
        result['fm_gate', b] = .5 * (result['fm', b]/sd['fm'] + zg)
    return result


def _raw_export(archive, area, n):
    with np.load(archive, allow_pickle=False) as f:
        rows = f['area']
    require(rows.shape == (n, 8192) and np.array_equal(rows[:794], area), 'raw export order')
    raw = np.empty((n, 16384), np.float32)
    for start in range(0, n, 128):
        block = slice(start, start+128)
        raw[block] = intensity(rows[block])
    return raw


def _predict(base, out, roster, workers, pins, exported, supervised):
    swap, n, archive, sha = exported
    cached = _RAW_HEAD.get((base, sha, supervised), {})
    frozen, e0 = [np.load(out/name, mmap_mode='r', allow_pickle=False)
                  for name in ('pretrained.npy', 'epoch0.npy')]
    require(frozen.dtype == e0.dtype == np.float32 and frozen.ndim == 2 and
            frozen.shape[0] == n and frozen.shape[1] in (49152, 65536) and
            e0.shape == (794, frozen.shape[1]), 'frozen dimensions')
    area = np.load(pin(base/'full7_v1/encoded/area.npy'), allow_pickle=False)
    features = {'fm': frozen}
    if not cached:
        features['raw'] = _raw_export(archive, area, n)
    raw, fm = gram(intensity(area)), gram(frozen[:794])
    blocks = dict(raw=(raw,), e0=(gram(e0),), fm=(fm,), fm_raw=(fm, raw))
    locked = {name: pin(base/name, expected) for name, expected in HISTORICAL.items()}
    cfg = json.loads(locked['m2_lockin_v1/fit/private/source.json'].read_bytes())
    with np.load(locked['bin_ablation_v1/gate/margins.npz'], allow_pickle=False) as bank:
        gate = {key: bank[key] for key in bank.files}
    result = {(arm, b): np.full((5, 794) if not b else (5, 20, 794), np.nan)
              for b in BUDGETS for arm in ARMS if (arm, b) not in cached}
    external = {key: [] for key in result}

    def fit_one(job):
        k, j = job
        rows = roster.folds[k, j, 2][0]
        source = old.labels(base, roster, rows)
        return _direction(k, j, roster, source, blocks, features, swap, gate, cfg, supervised)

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
    result.update(cached)
    errors = {}
    for arm, rel, key in (('raw', 'bin_ablation_v1/fit/private/all.npz', 'full_int_'),
                          ('a0', 'm2_lockin_v1/fit/private/all.npz', 'a0_')):
        with np.load(locked[rel], allow_pickle=False) as control:
            for b, suffix in BUDGETS.items():
                actual, expected = result[arm, b], control[key+suffix]
                np.testing.assert_allclose(actual, expected, atol=1.e-8, rtol=0)
                np.testing.assert_array_equal(actual >= 0, expected >= 0)
                errors[f'{arm}_{b}'] = float(np.abs(actual-expected).max())
    require(all(digest(out/k) == v for k, v in pins.items()), 'features changed')
    path = out/'margins.npz'
    with path.open('xb') as f:
        np.savez(f, **{f'{key}_{b}': v for (key, b), v in result.items()})
    seal = dict(features=pins, margins=digest(path), replay_max=errors, exported=sha)
    with (out/'predictions.json').open('x') as f:
        json.dump(seal, f, sort_keys=True, allow_nan=False)
    if not cached:
        _RAW_HEAD.clear()
        _RAW_HEAD[base, sha, supervised] = {k: v for k, v in result.items() if k[0].startswith('hraw')}
    return seal


def _panels():
    seven = tuple(range(7))
    six = tuple(i for i in seven if STUDIES[i] != 'Zenodo15409053')
    require(sum(COUNTS[i] for i in six) == 438, 'six-study denominator')
    return {**{s: ((i,), (1,)) for i, s in enumerate(STUDIES)},
            'seven': (seven, COUNTS[:7]), 'macro': (seven, (1,)*7),
            'six': (six, tuple(COUNTS[i] for i in six))}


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
                for method, prefix in (('a0', 'a0_'), ('raw', 'full_int_')):
                    if record['method'] != prefix+tail:
                        continue
                    row = table[record['group']][str(b)][method]
                    for key, src in (('auc', 'auc'), ('acc', 'acc'),
                                     ('ba', 'balanced_acc'), ('positive', 'positive_rate')):
                        old_values = [float(record[src+s]) for s in ('', '_low', '_high')]
                        np.testing.assert_allclose(row[key], old_values, rtol=0, atol=1.e-10)
                    checked += 1
    require(checked == 54, 'control replay count')


def run(base, out, workers=4):
    """Only the sealed Phase 2 caller may provide frozen readout inputs."""
    from .head import score as supervised
    base, out = Path(base).resolve(), Path(out).resolve()
    require(out.is_relative_to(base/'fm2_triplet_v22') and 1 <= workers <= 7, 'output or workers')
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
        seal = _predict(base, out, roster, workers, pins, exported, supervised)
    with np.load(pin(out/'margins.npz', seal['margins']), allow_pickle=False) as f:
        pred = {(arm, b): f[f'{arm}_{b}'] for arm in ARMS for b in BUDGETS}
    # Final outcomes are projected only after every arm's margins are fixed.
    target = old.labels(base, roster, np.arange(693))
    target.update(old.labels(base, roster, np.arange(693, 794), hz=True))
    table = summarize(roster, np.asarray([target[i] for i in range(794)]), pred)
    _verify_controls(base, table)
    path = out/'result.json'
    if path.exists():
        require(json.loads(path.read_text()) == table, 'result drift')
    else:
        with path.open('x') as f:
            json.dump(table, f, allow_nan=False, sort_keys=True)
    return table
