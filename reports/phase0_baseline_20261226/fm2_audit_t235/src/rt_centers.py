"""Direct WCB C summaries and a separate identity check for the historic RT statistic."""
import json
import os

import numpy as np
from scipy.stats import spearmanr

from . import rt


def centers(x):
    """Per window median of injection medians. Missing fits contribute no values."""
    mask = x[..., :20].any(-1)
    values = np.median(x[..., 20:40].astype(np.float64), axis=-1)
    observed = mask.any(0)
    result = np.full(mask.shape[1], np.nan)
    masked = np.where(mask, values, np.nan)
    result[observed] = np.nanmedian(masked[:, observed], axis=0)
    return result, mask.mean(0)


def correlation(a, b, keep):
    x, y = a[keep], b[keep]
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('empty fit inside eligible subset')
    if len(x) < 3 or not np.ptp(x) or not np.ptp(y):
        return None
    return float(spearmanr(x, y).statistic)


def run():
    roster, data, active = rt.load()
    names = rt.old.STUDIES[:3]
    groups = roster.groups[:3]
    agg, freq = [], []
    for q in groups:
        assert np.array_equal(data[q, :, :20].any(2), active[q])
        a, f = centers(data[q])
        agg.append(a)
        freq.append(f)
    x = data[groups[1]]
    v, f = centers(rt.reverse(x, 'valid_C'))
    a, af = centers(rt.reverse(x, 'all_C'))
    np.testing.assert_equal(af, f)
    np.testing.assert_equal(f, freq[1])
    np.testing.assert_equal(v, a)
    np.testing.assert_allclose(v, 1800.-agg[1], atol=1.3e-4, rtol=0, equal_nan=True)
    table = {}
    for level in ['any', .05, .10, .20, .30, .50, .75, .95, 1.]:
        observed = [r > 0 if level == 'any' else r >= level for r in freq]
        row = {}
        for j in (0, 2):
            for label, keep in [('pair', observed[1] & observed[j]),
                                ('three', np.logical_and.reduce(observed))]:
                row[names[j]+'_'+label] = {
                    'shared': int(keep.sum()),
                    'before': correlation(agg[1], agg[j], keep),
                    'reversed': correlation(v, agg[j], keep),
                }
        table[str(level)] = row
    # No MS1 areas or per-scan times are edited. This is rank reversal by
    # construction and cannot serve as an empirical check of WCB transfer.
    d = rt.BASE/'full7_v1/encoded'
    meta = rt.read(rt.old.pin(d/'verified.json',
                              'a429354389d3f5c272b6193bd60a2f3ccd7b765b0d3c03161875e7d9ce07e859'))
    area, time = [np.load(rt.old.pin(d/key, meta['outputs'][key]), allow_pickle=False,
                          mmap_mode='r') for key in ('area.npy', 'center.npy')]
    common = np.all(area[np.concatenate(groups)] > 0, axis=0)
    assert common.sum() == 1056
    times = [np.median(time[q].astype(np.float64), axis=0) for q in groups]
    identity = {names[j]: dict(n=int(common.sum()),
                              original=correlation(times[1], times[j], common),
                              one_minus_t=correlation(1.-times[1], times[j], common))
                for j in (0, 2)}
    report = dict(wcb_common=table, time_only_algebra=identity, code=rt.old.digest(rt.Path(__file__)))
    path = rt.OUT/'centers.json'
    with path.open('x') as file:
        json.dump(report, file, sort_keys=True, allow_nan=False)
    print(rt.old.digest(path))


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only')
    os.umask(0o077)
    rt.OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    run()
