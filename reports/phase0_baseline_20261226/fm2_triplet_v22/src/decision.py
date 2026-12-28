"""Post-score checks on aggregate tables only. Never select a new epoch here."""
import json
from pathlib import Path
from hashlib import sha256
import math

ROOT = Path(__file__).resolve().parents[1]/'private/stage2'
PANELS = ('seven', 'breast', 'spain')
SITES = ('MTBLS6990', 'ST003740', 'MTBLS12985', 'MSV000087756', 'Zenodo15409053',
         'MTBLS1839', 'MTBLS3628')
N = (151, 63, 40, 17, 255, 138, 29)
METHODS = ('raw', 'e0', 'fm', 'fm_raw', 'a0', 'fm_gate', 'hraw', 'he0', 'hfm',
           'train', 'test', 'htrain', 'htest', 'hraw_train', 'hraw_test')


def read(path, digest):
    b = path.read_bytes()
    if sha256(b).hexdigest() != digest:
        raise ValueError('unverified aggregate or protocol')
    return json.loads(b)


def gate(d, method):
    """Apply all predeclared thresholds to a single backbone and a single head."""
    if method not in ('fm', 'hfm'):
        raise ValueError('fusion and raw controls cannot be promoted')
    h = method[:-2]

    def metric(panel, ref='', m='auc'):
        return d[panel]['10'][method+('-'+ref if ref else '')][m]

    result = {}
    for control in ('raw', h+'e0'):
        for m in ('auc', 'acc'):
            result[control+'_'+m] = metric('seven', control, m)[1] > 0
    result['macro'] = metric('macro')[0] >= .7164
    result['six'] = metric('six', 'raw')[0] >= -.01
    for group in ('seven', 'hz'):
        for side in ('train', 'test'):
            point, lower, _ = metric(group, h+side)
            result[group+'_'+side] = point >= .15 and lower > 0
    result['hz'] = metric('hz')[0] >= .80
    result['hz_vs_init'] = metric('hz', h+'e0')[0] >= -.03
    result['polar'] = metric('polar')[0] >= .75
    result['apolar'] = metric('apolar')[0] >= .62
    result['apolar_order'] = metric('apolar', h+'train')[0] >= 0
    return result


def validate(d):
    for budget in ('0', '5', '10'):
        for panel, block in d.items():
            r = block[budget]
            for k in METHODS:
                v = r[k]['auc']
                if len(v) != 3 or not all(0 <= a <= 1 for a in v):
                    raise ValueError('invalid AUC')
            for key, metrics in r.items():
                if '-' not in key:
                    continue
                left, right = key.split('-')
                for m in ('auc', 'acc'):
                    if m in metrics:
                        v, lo, hi = metrics[m]
                        expected = r[left][m][0] - r[right][m][0]
                        if not math.isclose(v, expected, abs_tol=1.e-10) or not -1 <= lo <= hi <= 1:
                            raise ValueError((panel, key, m, 'paired estimate'))
        for k in METHODS:
            for m in ('auc', 'acc'):
                for panel, weights in [('seven', N), ('macro', [1]*7), ('six', (*N[:4], 0, *N[5:]))]:
                    s = sum(w*d[p][budget][k][m][0] for p, w in zip(SITES, weights))/sum(weights)
                    if abs(d[panel][budget][k][m][0]-s) > 1.e-10:
                        raise ValueError('study weights')


def audit(exported, checksums):
    if set(checksums) != set(PANELS):
        raise ValueError('missing panel')
    features = read(ROOT/'export.json', exported)
    tables = {name: {} for name in features['index']}
    for panel in PANELS:
        src = read(ROOT/(panel+'.json'), checksums[panel])
        config = read(ROOT/(panel+'_plan.json'), src['before'])
        if config['exported'] != exported or set(src['results']) != tables.keys():
            raise ValueError('changed model set')
        for module, digest in config['code'].items():
            if sha256(Path(__file__).with_name(module+'.py').read_bytes()).hexdigest() != digest:
                raise ValueError('changed evaluation code')
        for name, target in tables.items():
            block = read(ROOT/name/panel/'result.json', src['results'][name])
            if set(block).intersection(target):
                raise ValueError('duplicate panel')
            target.update(block)
    passed = []
    for name, t in tables.items():
        validate(t)
        for method in ('fm', 'hfm'):
            results = gate(t, method)
            if all(results.values()):
                passed.append((name, method))
        for panel in t:
            for b in ('0', '5', '10'):
                for k in ('raw', 'hraw', 'a0', 'hraw_train', 'hraw_test'):
                    if t[panel][b][k] != next(iter(tables.values()))[panel][b][k]:
                        raise ValueError('control replay drift')
    if not tables:
        raise ValueError('empty roster')
    return tables, passed
