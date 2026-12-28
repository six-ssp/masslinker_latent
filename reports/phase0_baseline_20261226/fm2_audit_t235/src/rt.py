"""Retrospective Wenzhou C reversal. Fixed LODO source models and score cuts."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

from masslinker_latent.fm2 import eval_seven as old

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'private/rt'
BASE = ROOT.parent
R = BASE.parent
PEER = R/'path_peer_20261226/raw'
SITE = 'ST003740'
MODES = ('original', 'all_C', 'valid_C')


def reverse(x, mode):
    """The archived order is W[20], C[20], B[20]. Keep a fitted center at 0 valid."""
    if mode not in MODES or x.shape[-1] != 60:
        raise ValueError('WCB layout')
    result = x.copy()
    if mode != 'original':
        c = x[..., 20:40]
        fit = x[..., :20].any(-1, keepdims=True)
        result[..., 20:40] = 1800-c if mode == 'all_C' else np.where(fit, 1800-c, c)
    return result


def read(p):
    return json.loads(p.read_bytes())


def ledger():
    return read(old.pin(PEER/'manifest.json',
                        '87f48cd03cf8b1ceb4de618f470fd44b444cfce43a1b6702ddc5a772be2fc1e6'))


def load():
    roster = old.load_roster(BASE)
    ids = roster.ids[:693]
    inp = ledger()['inputs']
    path = R/'study_direction_pathways_20261205/studies.npz'
    data = np.zeros((len(ids), 1828, 60), np.float32)
    with np.load(old.pin(path, inp[str(path.relative_to(R.parent))]), allow_pickle=False) as f:
        pos = {k: i for i, k in enumerate(f['sha'])}
        ptr, w, x = f['ptr'], f['windows'], f['values']
        for i, key in enumerate(ids):
            j = pos[key]
            sl = slice(*ptr[j:j+2])
            data[i, w[sl]] = x[sl]
    measure = R/'pathway_coverage_20261226/measure'
    meta = read(old.pin(measure/'manifest.json',
                        '6beff83b728b2d61777885419f2e6de33c620c2e6cec4f03e16ab0634c2ab7bf'))
    with np.load(old.pin(measure/'clinical.npz', meta['outputs']['clinical.npz']),
                 allow_pickle=False) as f:
        pos = {k: i for i, k in enumerate(f['ids'])}
        active = f['fit'][[pos[h] for h in ids]]
    q = roster.groups[1]
    assert len(q) == 63 and (roster.site[q] == SITE).all()
    assert np.array_equal(data[q, :, :20].any(-1), active[q])
    assert not data[q][~active[q]].any()
    return roster, data, active


def physics(roster, data, active):
    root = BASE/'full7_v1/encoded'
    outputs = read(old.pin(root/'verified.json',
                           'a429354389d3f5c272b6193bd60a2f3ccd7b765b0d3c03161875e7d9ce07e859'))['outputs']
    area, center = [np.load(old.pin(root/k, outputs[k]), mmap_mode='r', allow_pickle=False)
                    for k in ('area.npy', 'center.npy')]
    sites = roster.groups[:3]
    shared = np.all(area[np.concatenate(sites)] > 0, 0)
    assert shared.sum() == 1056
    times = [np.median(center[q][:, shared], 0) for q in sites]
    intensities = [np.median(np.log1p(area[q][:, shared]), 0) for q in sites]
    archive = read(old.pin(BASE/'bin_ablation_v1/physics/metrics.json',
                           'c46e95e59af3221ba5b3a11aae04e43c4ede1e32006b8ddd29ec2713903a7586'))
    pairs = {}
    for i, j in [(1, 0), (1, 2), (0, 2)]:
        key = old.STUDIES[i] + '-' + old.STUDIES[j]
        values = dict(rho_time_shared=float(spearmanr(times[i], times[j]).statistic),
                      rho_intensity_shared=float(spearmanr(intensities[i], intensities[j]).statistic))
        for field, v in values.items():
            assert abs(archive['pairs']['1.0']['pairs'][key][field] - v) < 1.e-12
        pairs[key] = values
    q = sites[1]
    x, fitted = data[q], active[q]
    valid = reverse(x, 'valid_C')
    all_c = reverse(x, 'all_C')
    diff = (all_c != valid)
    assert np.array_equal(diff[..., 20:40].all(-1), ~fitted)
    return dict(common_mass_bins=int(shared.sum()), pairs=pairs,
                windows=int(fitted.size), fitted=int(fitted.sum()), empty=int((~fitted).sum()),
                centers_modified_on_empty=int(diff.sum()),
                fitted_centers_at_zero=int((x[fitted][:, 20:40] == 0).sum()),
                fitted_center_range=[float(v) for v in np.quantile(x[fitted][:, 20:40], (0, 1))])


def prediction_inputs():
    controls = ledger()
    def rows(file):
        p = old.pin(PEER/file, controls['outputs'][file])
        with p.open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))
    scaled = {int(r['roster']): r for r in rows('choices.csv')
              if r['direction'] == SITE and r['method'] == 'scaled'}
    check = {(int(r['roster']), r['sha']): float(r['scaled'])
             for r in rows('predictions.csv') if r['study'] == SITE}
    split = read(old.pin(R/'rank_transfer_20261226/splits.json'))
    original = []
    for k in range(5):
        p = R/f'pathway_background_20261205/raw_polarity_{SITE}_{k}.json'
        item = read(old.pin(p, controls['inputs'][str(p.relative_to(R.parent))]))
        d = split[str(k)][SITE]
        assert (item['source'], item['extra'], item['sha']) == (d['primary'], d['extra'], d['target'])
        original.append(item['arms']['selected'])
    return scaled, check, split, original


def predict_ml():
    from scripts.evaluate_wolrab_to_beijing_lipid49 import classifiers
    from threadpoolctl import threadpool_limits
    for name in ['common.py', 'fit.py']:
        old.pin(PEER/name, ledger()['inputs'][str((PEER/name).relative_to(R.parent))])
    sys.path.insert(0, str(PEER))
    import fit
    roster, data, active = load()
    q = roster.groups[1]
    meta = physics(roster, data, active)
    scaled, check, split, original = prediction_inputs()
    fit.index = {h: i for i, h in enumerate(roster.ids)}
    fit.site = dict(zip(roster.ids, roster.site))
    fit.split, fit.phase, fit.hz = split, ([], []), []
    scores = {arm+'_'+mode: [] for arm in ('single', 'scaled') for mode in MODES}
    errors, configs = [], []
    with threadpool_limits(1):
        for k in range(5):
            src = roster.folds[k, 1, 2][0]
            assert not np.isin(src, q).any() and SITE not in roster.site[src]
            labels = old.labels(BASE, roster, src)
            fit.lab = {roster.ids[i]: y for i, y in labels.items()}
            inds, tasks, _, y, w, held = fit.groups(k, SITE, 2)
            n = len(src)
            np.testing.assert_array_equal(inds[:n], src)
            assert set(inds[n:]) == set(q)
            order = np.array([held.index(h) for h in roster.ids[q]])
            cfg, alt = original[k], scaled[k]
            key = tuple(cfg['config'])
            bkey = (alt['family'], float(alt['C_or_alpha']), float(alt['gamma']))
            configs.append(dict(single=key, batch=bkey, cut=cfg['cutoff'], batch_cut=float(alt['bias'])))
            for mode in MODES:
                # Restore the registered training-only coordinate selection. No target label vector.
                dense = data[inds]
                dense[n:] = reverse(dense[n:], mode)
                flat = dense.reshape(len(inds), -1)
                use = np.ptp(flat[:n], axis=0) > 1.e-8
                z = np.ascontiguousarray(flat[:, use])
                target = np.r_[y, np.full(len(held), -1)]
                single = classifiers(z, target, np.arange(n), np.arange(n, len(inds)), [key])[key]
                single = single - cfg['cutoff']
                del z, flat
                # fit.gram multiplies raw WCB by active. Preserve the all-C
                # intervention after this operation by bypassing that multiply
                # on query rows only. The scaled arm never uses the mask as input.
                fit.active = active[inds]
                if mode == 'all_C':
                    fit.active[n:] = True
                fit.wcb = dense
                fit.GRID = [bkey]
                mapped = fit.gram(np.arange(len(inds)), tasks, n)['scaled']
                batch = fit.learn(mapped, y, w)[0] - float(alt['bias'])
                del fit.wcb, dense
                if mode == 'original':
                    refs = [np.asarray(cfg['scores']) - cfg['cutoff'],
                            np.asarray([check[k, h] for h in held])]
                    for a, b in zip((single, batch), refs):
                        diff = float(np.abs(a-b).max())
                        assert diff < 1.e-7 and np.array_equal(a >= 0, b >= 0), (k, diff)
                        errors.append(diff)
                scores['single_'+mode].append(single[order])
                scores['scaled_'+mode].append(batch[order])
                print(k, mode, 'scored', flush=True)
    seal('ml', scores, dict(physics=meta, configs=configs, max_replay_error=max(errors)))


def seal(name, scores, meta):
    out = OUT/(name+'.npz')
    arrays = {k: np.asarray(v) for k, v in scores.items()}
    assert all(v.shape == (5, 63) and np.isfinite(v).all() for v in arrays.values())
    with out.open('xb') as f:
        np.savez(f, **arrays)
    meta.update(sha=old.digest(out))
    with (OUT/(name+'.json')).open('x') as f:
        json.dump(meta, f, sort_keys=True, allow_nan=False)
    print('sealed', name, meta['sha'], flush=True)


def evaluate():
    roster = old.load_roster(BASE)
    scores, metadata = {}, {}
    for key in ['ml', 'gate']:
        meta = metadata[key] = read(OUT/(key+'.json'))
        with np.load(old.pin(OUT/(key+'.npz'), meta['sha']), allow_pickle=False) as f:
            scores.update({k: f[k] for k in f.files})
    q = roster.groups[1]
    labels = old.labels(BASE, roster, q)
    y = np.array([labels[i] for i in q], bool)
    weights = old.draws(y, 1)
    table = {}
    for arm in ('single', 'scaled', 'gate'):
        runs = {mode: old.metrics(scores[arm+'_'+mode], y, weights) for mode in MODES}
        rows = {mode: old.describe(a) for mode, (a, _) in runs.items()}
        for a, b in [('all_C', 'original'), ('valid_C', 'original'), ('all_C', 'valid_C')]:
            diff = old.describe(runs[a][0]-runs[b][0])
            delta = runs[a][1]-runs[b][1]
            diff['rosters_up_auc_acc'] = (delta > 1.e-12).sum(0).tolist()
            rows[a+'-'+b] = diff
        table[arm] = rows
    report = dict(n=len(q), paired_draws=5000, sources=metadata, scores=table)
    with (OUT/'summary.json').open('x') as f:
        json.dump(report, f, sort_keys=True, allow_nan=False)
    print('summary', old.digest(OUT/'summary.json'))


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only')
    os.umask(0o077)
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    {'ml': predict_ml, 'eval': evaluate}[sys.argv[1]]()
