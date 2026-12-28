"""Audit signed paired aggregates, keeping pure and equal-energy controls separate."""
from hashlib import sha256
from pathlib import Path
import json
import math

from reports.phase0_baseline_20261226.fm2_triplet_v22.src.decision import N, SITES, read
from reports.phase0_baseline_20261226.fm2_triplet_v22.src.tables import TITLE, SEVEN, BREAST

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'private/stage2'
NAMES = ('B6', 'T2_full', 'T2_proj', 'T3_full', 'T3_proj', 'T5_full', 'T5_proj')
PANELS = SEVEN + BREAST + ('polar','apolar')
ARMS = ('raw','e0','e0_raw','fm','fm_raw','train','test','jtrain','jtest')
CONTRASTS = ('fm-raw','fm-e0','fm-train','fm-test','fm_raw-raw','fm_raw-e0_raw',
             'fm_raw-fm','fm_raw-jtrain','fm_raw-jtest')


def check_gate(d, arm):
    if arm not in ('fm','fm_raw'):
        raise ValueError('unregistered method')
    ctrl, prefix = ('e0','') if arm == 'fm' else ('e0_raw','j')

    def at(panel, contrast='', metric='auc'):
        return d[panel]['10'][arm+('-'+contrast if contrast else '')][metric]

    checks = {}
    for label, key in [('raw','raw'),('init',ctrl)]:
        for metric in ('auc','acc'):
            checks[label+'_'+metric] = at('seven',key,metric)[1] > 0
    checks['macro'] = at('macro')[0] >= .7164
    checks['six'] = at('six','raw')[0] >= -.01
    for panel in ('seven','hz'):
        for side in ('train','test'):
            value, low, _ = at(panel,prefix+side)
            checks[panel+'_'+side] = value >= .15 and low > 0
    checks['hz'] = at('hz')[0] >= .80
    checks['hz_init'] = at('hz',ctrl)[0] >= -.03
    checks['polar'] = at('polar')[0] >= .75
    checks['apolar'] = at('apolar')[0] >= .62
    checks['apolar_order'] = at('apolar',prefix+'train')[0] >= 0
    return checks


def validate(d):
    for b in ('0','5','10'):
        for panel in PANELS:
            row = d[panel][b]
            metrics = ('auc',) if panel in ('breast_day','breast_other_day') else ('auc','acc')
            for metric in metrics:
                for key in ARMS+CONTRASTS:
                    mean, low, high = row[key][metric]
                    floor = -1 if '-' in key else 0
                    if not (floor <= mean <= 1 and floor <= low <= high <= 1):
                        raise ValueError((panel, key, metric))
                    if '-' in key:
                        a, c = key.split('-')
                        if abs(mean-(row[a][metric][0]-row[c][metric][0])) > 1.e-10:
                            raise ValueError('paired delta')
        for key in ARMS:
            for metric in ('auc','acc'):
                for panel, weights in [('seven', N), ('macro', [1]*7), ('six', (*N[:4],0,*N[5:]))]:
                    v = sum(w*d[p][b][key][metric][0] for w,p in zip(weights,SITES))/sum(weights)
                    if not math.isclose(v,d[panel][b][key][metric][0],abs_tol=1.e-10):
                        raise ValueError('study denominator')


def audit(exported, receipts):
    signed = read(OUT/'export.json', exported)
    if set(signed['index']) != set(NAMES) or set(receipts) != {'seven','breast','spain'}:
        raise ValueError('incomplete')
    tables = {name:{} for name in NAMES}
    for panel, digest in receipts.items():
        seal = read(OUT/(panel+'.json'),digest)
        plan = read(OUT/(panel+'_plan.json'),seal['before'])
        if set(seal['results']) != set(NAMES) or plan['exported'] != exported:
            raise ValueError('scope')
        for module, expected in plan['code'].items():
            if sha256(Path(__file__).with_name(module+'.py').read_bytes()).hexdigest() != expected:
                raise ValueError('code drift')
        for name in NAMES:
            entry = read(OUT/name/panel/'result.json',seal['results'][name])
            if set(entry).intersection(tables[name]):
                raise ValueError('duplicate panel')
            tables[name].update(entry)
    for name, table in tables.items():
        validate(table)
        for p in PANELS:
            for b in ('0','5','10'):
                for m in ('auc','acc'):
                    if table[p][b]['raw'].get(m) != tables['B6'][p][b]['raw'].get(m):
                        raise ValueError('raw comparator drift')
    return tables


def show(r):
    def fmt(xs, mult, precision):
        m, l, h = [x*mult for x in xs]
        return f'{m:.{precision}f} [{l:.{precision}f}, {h:.{precision}f}]'
    return fmt(r['auc'],1,4)+' | '+(fmt(r['acc'],100,2) if 'acc' in r else '—')


def detail(name,d):
    labels = dict(zip(ARMS,('原谱','初始','初始＋原谱','冻结','冻结＋原谱','训换','测换','双块训换','双块测换')))
    lines = [f'# {name}｜冻结岭完整对照',
             '[返回总报告](../reply-masslinker-audit-t235-20261228.md)',
             'full 表示完整骨干，proj 表示位置保持投影，B6 使用完整骨干。原谱为无 RT 强度两列。'
             '“＋原谱”按来源拟合折等能量拼接。两块同步使用相同的格内强度交换。'
             '单独的训换、测换只评估单块冻结模型。Δ 均为前者减后者。每列数值后为 5,000 次配对重抽的 95% 区间。'
             'ACC 为百分数，差值为百分点。同日与异日仅定义配对 AUC。']
    for p in PANELS:
        suffix = ' · '+p if p.startswith(('MTBLS','MSV','ST','Zenodo')) else ''
        lines += ['## '+TITLE[p]+suffix]
        table = ['| 参照 | 方案或配对差 | AUC | ACC |','| --- | --- | --- | --- |']
        for b in ('0','5','10'):
            for arm in ARMS+CONTRASTS:
                label = ' − '.join(labels[v] for v in arm.split('-'))
                table.append(f'| {b} | {label} | {show(d[p][b][arm])} |')
        lines.append('\n'.join(table))
    return '\n\n'.join(lines)+'\n'


def run(receipts):
    tables = audit('193845ad94d23c23682599af2f0740d20fe85d8691d82a6ec8eabeb8dbe3ef7d', receipts)
    output = ROOT/'tables'
    output.mkdir(exist_ok=True)
    result = {}
    for name, d in tables.items():
        (output/(name+'.md')).write_text(detail(name,d))
        for arm in ('fm','fm_raw'):
            failed = [k for k,ok in check_gate(d,arm).items() if not ok]
            result[name+'_'+arm] = failed
            print(name, arm, failed)
    with (ROOT/'private/adjudication.json').open('x') as f:
        json.dump(dict(receipts=receipts, failures=result), f, sort_keys=True)


if __name__ == '__main__':
    import sys
    run(dict(zip(('seven','breast','spain'),sys.argv[1:],strict=True)))
