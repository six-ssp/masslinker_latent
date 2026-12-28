"""CPU-only source OOF occlusion distillation, one fixed affine token head.

Scoring uses no patient outcome in a target study. Reconstruction of historical
Ridge panels serves as a separate audit. Neither the projection nor classifier
is selected using those scores.
"""
import os
from pathlib import Path

import numpy as np

from masslinker_latent.fm.evaluation.readout_v2 import source_fit
from .folds import BASE, OUT, TAGS, old, require, seven, source_inputs

LOCK = '1c6349d7c0b05926dc062fce2aa29228d0e5cea9661fe32f71eb002b14041bd9'
BANK = BASE.parent/'fm2_audit_t235/private/stage2/T2_full'
SEVEN_MARGINS = 'a40ed998f4cf47b4bab34075bb47cff14f25f1f3fcb143bb1c1965a37ba5e234'
SPAIN_MARGINS = '98c28392345b8e5be7b73447ac8fb66bf286f04f417f182c58bbc0ab3802797d'
SEVEN_RESULT = '24397ffcfa29074f022df195ad9954f8e57e63a4b7ff6fb8b95927583d018aa2'
SPAIN_RESULT = '92a80e4d9ff0ee8a7b2c7a2be07c635867981f9cf8ceb0e43428cf7751068885'


def query_refs(query, refs):
    pos = np.full(len(refs), -1, dtype=int)
    pos[query] = np.arange(len(query))
    panels = pos[refs[query]]
    require(panels.min() >= 0 and (panels != np.arange(len(query))[:, None]).all(),
            'reference outside query or self')
    return panels[None, ...]


def ridge(gram, train, test, y, groups, main, refs):
    return seven.score((gram,), train, test, y, groups[train], main, query_refs(test, refs))[10][0]


def ridge_bank(gram, rows, study, refs):
    """Reproduce the source-weighted M1 before cutoff, using one fixed panel."""
    scores = {tag: ridge(gram, *row, study, main, refs)
              for tag, (*row, main) in rows.items()}
    with np.load(seven.pin(BANK/'seven/margins.npz', SEVEN_MARGINS), allow_pickle=False) as a:
        original = a['fm_10'][0, 0]
    for tag in TAGS[:5]:
        diff = scores[tag] - original[rows[tag][1]]
        np.testing.assert_allclose(diff, diff[0], atol=1.e-8, rtol=0.)
    # Spain averaged standardized margins over all 20 panels before its AUC.
    train, test, y, main = rows['es']
    panels = old.spain.refs(old.spain.baseline(BASE.parent)['POLAR'])
    np.testing.assert_array_equal(query_refs(test, refs)[0], panels[0])
    full = seven.score((gram,), train, test, y, study[train], main, panels)[10].mean(0)
    with np.load(seven.pin(BANK/'spain/frozen_scores.npz', SPAIN_MARGINS), allow_pickle=False) as f:
        prev = f['POLAR_fm_ref10']
    np.testing.assert_allclose(full/full.std() - full.mean()/full.std(),
                               (prev-prev.mean())/prev.std(), rtol=0., atol=1.e-8)
    return scores


def history():
    seven_result = old.read(BANK/'seven/result.json', SEVEN_RESULT)
    spain_result = old.read(BANK/'spain/result.json', SPAIN_RESULT)
    table = {tag: seven_result[site]['10']['fm']['auc'] for tag, site in
             zip(TAGS[:6], seven.STUDIES[:5]+('hz',), strict=True)}
    table['es'] = spain_result['polar']['10']['fm']['auc']
    return table


def inner_rows(sites, main):
    """Never leave the same study on both sides of an inner teacher fit."""
    require(0 < main <= len(sites) and len(np.unique(sites)) > 1, 'source studies')
    require(not np.isin(sites[:main], sites[main:]).any(), 'overlapping study roles')
    for site in np.unique(sites):
        fit, query = np.flatnonzero(sites != site), np.flatnonzero(sites == site)
        primary = int((fit < main).sum()) or len(fit)
        yield fit, query, primary


def occlude(x, centered, study, fit, query, fit_y, main):
    require(not np.isin(study[fit], study[query]).any(), 'teacher leakage')
    model = source_fit((x[fit],), fit_y, study[fit], main, 1.)
    # Exact change after replacing the token with its own reference mean.
    # Full-stream renormalization accounts for all 512 tokens.
    return old.effects(centered[query], model.coefficient, model.sd)


def teachers(x, centered, study, train, test, train_y, main):
    require(len(train_y) == len(train) and not np.isin(study[train], study[test]).any(),
            'outer fold leakage')
    oof = np.full((len(train), 256), np.nan)
    for fit, query, primary in inner_rows(study[train], main):
        oof[query] = occlude(x, centered, study, train[fit], train[query], train_y[fit], primary)
    require(np.isfinite(oof).all(), 'missing OOF effects')
    return oof, occlude(x, centered, study, train, test, train_y, main)


def linear_head(tokens, effect):
    """Fixed alpha=1 signed ridge with intercept. Fold scaling into the weights."""
    require(tokens.shape[:2] == effect.shape and np.isfinite(tokens).all()
            and np.isfinite(effect).all(), 'invalid teacher or token shape')
    x = tokens.reshape(-1, tokens.shape[-1]).astype(np.float64)
    y = effect.ravel()
    mean, std = x.mean(0), x.std(0)
    std[std <= 1.e-12] = 1.
    x -= mean
    x /= std
    w = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y-y.mean()))/std
    b = float(y.mean()-mean @ w)
    return w, b


def top(effect):
    return np.argsort(-np.abs(effect), axis=1, kind='stable')[:, :3]


def recall(predicted, target):
    return np.any(predicted[:, :, None] == target[:, None, :], axis=2).mean(1)


def frequency(teacher, size, names):
    votes = np.bincount(top(teacher).ravel(), minlength=teacher.shape[1])
    common = np.lexsort((names, -votes))[:3]
    return np.tile(common, (size, 1))


def paired(predicted, target, seed):
    """5,000 paired within-study samples. This endpoint needs no disease labels."""
    n = len(target)
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=5000)])/n
    draws = {key: weights @ recall(values, target) for key, values in predicted.items()}
    for control in ('freq', 'swap'):
        draws['real-'+control] = draws['real']-draws[control]
    return draws


def summary(samples):
    return {key: [float(z[0]), *np.quantile(z[1:], [.025, .975]).tolist()]
            for key, z in samples.items()}


def evaluate(rows, raw, centered, study, swap, names):
    values, diagnostics = {}, {}
    for index, (tag, (train, test, train_y, main)) in enumerate(rows.items()):
        source, held = teachers(raw, centered, study, train, test, train_y, main)
        w, b = linear_head(centered[train, :256], source)
        require(w.shape == (128,), 'expected 129 affine parameters')
        matched = top(centered[test, :256] @ w + b)
        mismatched = top(centered[swap[test], :256] @ w + b)
        high = frequency(source, len(test), names)
        predictions = dict(real=matched, freq=high, swap=mismatched)
        values[tag] = paired(predictions, top(held), 61228 + index)
        diagnostics[tag] = dict(n=len(test), distinct_top3=int(len(np.unique(
            np.sort(matched, axis=1), axis=0))))
        print(tag, summary(values[tag]), flush=True)
    for group, tags in [('lung', TAGS[:3]), ('pancreas', TAGS[3:5]), ('dev', TAGS[:5])]:
        values[group] = {key: np.average([values[t][key] for t in tags], axis=0,
                                         weights=[len(rows[t][1]) for t in tags])
                         for key in values[tags[0]]}
    return dict(arms={tag: summary(draws) for tag, draws in values.items()},
                diagnostics=diagnostics, parameters=129, bootstrap=5000)


def run():
    require(os.getenv('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    os.umask(0o077)
    study, refs, swap, y, features = source_inputs()
    rows = {}
    seal = old.read(OUT/'manifest.json', LOCK)
    for tag in TAGS[:-1]:
        path = seven.pin(OUT/(tag+'.npz'), seal['files'][tag])
        with np.load(path, allow_pickle=False) as f:
            train, test, labels = (f[k] for k in ('train', 'test', 'train_y'))
            np.testing.assert_array_equal(labels, y[train])
            np.testing.assert_array_equal(f['swap'], swap[test])
            rows[tag] = (train, test, labels, int(f['main']))
    source, pins = old.frozen()
    raw = np.concatenate(source['real'])
    centered = features['real']
    np.testing.assert_array_equal(old.center(raw, refs), centered)
    names = np.asarray(old.read(BASE.parents[2]/'assets/schema.json', pins['schema'])['pathways'])
    require(len(np.unique(names)) == 256, 'pathway dictionary')
    x = raw.reshape(len(raw), -1)
    ridge_scores = ridge_bank(seven.gram(x), rows, study, refs)
    ridge_sha = old.save(OUT/'ridge.npz', ridge_scores)
    print('same-panel Ridge sealed', ridge_sha, flush=True)
    result = evaluate(rows, x, centered, study, swap, names)
    result.update(historical_auc=history(), ridge=ridge_sha, pins=pins, folds=LOCK,
                  script=old.sha(Path(__file__)))
    print('rank sealed', old.save(OUT/'rank.json', result), flush=True)


if __name__ == '__main__':
    run()
