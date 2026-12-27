"""Aggregate-only physical validation. No downstream annotations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .frozen import locked
from .unlabelled import dataset, EPOCHS, group_indices, schedules


def ci(v):
    return np.percentile(v, [2.5, 97.5], axis=0).T.tolist()


def paired(rr, detail, groups, site, seed=20261227):
    rng = np.random.default_rng(seed)
    def resample(cells):
        return np.concatenate([rng.choice(ids, (100, len(ids))) for ids in cells], 1)
    def values(x, y):
        loss, null, wrong = y.T
        return np.column_stack((x, x[:, 2]-x[:, 1], x[:, 2]-x[:, 0],
                                1-loss/null, 1-wrong/null, (wrong-loss)/null))
    p = values(rr.mean(0, keepdims=True), detail.mean(0, keepdims=True))[0]
    draws = [values(rr[resample(groups)].mean(1), detail[resample(site)].mean(1))
             for _ in range(50)]
    return dict(zip(['raw', 'initial', 'pretrained', 'delta_initial', 'delta_raw',
                     'r2', 'mismatch', 'delta_mismatch'],
                    np.column_stack((p, ci(np.concatenate(draws)))).tolist()))


def table(rows, columns, path):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns.split(), extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def active_pairs(pool, plan):
    """Separate sampled pairs from those with at least one eligible hard negative."""
    scheduled, active = set(), set()
    n = 0
    for triplets in plan.reshape(-1, plan.shape[-2], 3):
        i, j, kind = triplets.T
        group = pool.group[i]*10000+pool.group[j]*10+kind
        donor = pool.person[i]
        mask = ((group[:, None] == group) & (donor[:, None] != donor)).any(1) & (kind > 0)
        scheduled.update(map(tuple, triplets[kind > 0]))
        active.update(map(tuple, triplets[mask]))
        n += int(mask.sum())
    def counts(pairs):
        return [sum(1 for row in pairs if k == row[2]) for k in (1, 2)]
    return dict(scheduled=counts(scheduled), active=counts(active), exposures=n)


def summarize(run, corpus, out):
    snapshot = locked(run)
    train, val = dataset(corpus)
    out.mkdir(mode=0o700, exist_ok=True, parents=True)
    rows = [json.loads(v) for v in (run/'events.jsonl').read_text().splitlines()]
    # Last completed replay of each step wins after an interrupted epoch.
    steps = {r['step']: r for r in rows if r['event'] == 'step'}
    batches = {(r['epoch'], r['batch']): r for r in rows if r['event'] == 'val_batch'}
    epochs = {r['epoch']: r for r in rows if r['event'] == 'epoch'}
    n = rows[0]['steps']
    if sorted(steps) != list(range(1, n*EPOCHS+1)):
        raise ValueError('step gap')
    for e, row in epochs.items():
        values = [v for (j, i), v in batches.items() if j == e]
        if sum(v['n'] for v in values) != val.n:
            raise ValueError('validation gap')
        if e:
            for name in ['mim', 'inv', 'pair', 'loss']:
                np.testing.assert_allclose(row[name], np.mean(
                    [steps[t][name] for t in range((e-1)*n+1, e*n+1)]), atol=1.e-7)
        with np.load(run/f'physical_{e:02d}.npz', allow_pickle=False) as f:
            rr = f['rr']
            detail = f['detail'].astype(np.float64)
            if e == 0:
                raw, initial = f['raw'], rr
            if e == snapshot['epoch']:
                best, errors = rr, detail
            np.testing.assert_allclose([rr.mean(), *detail.mean(0)[:2]], [row['mrr'], row['mse'], row['null']])
    table(steps.values(), 'step epoch batch lr loss mim inv pair null n_inv n_pair grad', out/'steps.csv')
    table(batches.values(), 'epoch batch n masked null mismatched', out/'validation.csv')
    table(epochs.values(), 'epoch lr loss mim inv pair mrr raw_mrr mse null r2 shuffled delta score',
          out/'epochs.csv')
    rr = np.column_stack((raw, initial, best))
    groups = np.split(np.arange(len(rr)), np.cumsum(list(map(len, val.retrieval)))[:-1])
    by_site = group_indices(val.study)
    results = paired(rr, errors, groups, by_site)
    results['schedule'] = active_pairs(train, schedules(train))
    if results['schedule']['exposures'] != sum(row['n_pair'] for row in steps.values()):
        raise ValueError('pair exposure count')
    results['retrieval'] = [[len(g), *rr[g].mean(0)] for g in groups]
    labels = [json.loads(s)['study'] for s in (corpus/'val.jsonl').read_text().splitlines()]
    results['r2_by_site'] = {labels[ix[0]]: s for ix, s in
                             zip(by_site, epochs[snapshot['epoch']]['site_r2'])}
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'corpus', 'out'):
        parser.add_argument(name, type=Path)
    ns = parser.parse_args()
    print(json.dumps(summarize(ns.run, ns.corpus, ns.out)))
