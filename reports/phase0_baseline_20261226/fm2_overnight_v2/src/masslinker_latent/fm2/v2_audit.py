"""Replay the locked decisions from private, outcome-free run receipts."""
import json
from pathlib import Path

import numpy as np

from .pack import sha
from .v2_plan import Config, eligible, priority, score, shortlist, first, refine
from .v2_pretrain import BASE, PRIVATE, pins, seal_check
from .v2_stage0 import check


def read(path):
    return json.loads(path.read_text())


def audit(folder=BASE):
    receipt = folder.parent/'top.json'
    top = read(receipt)
    protocol, wave = folder/'protocol.json', folder/'wave2.json'
    check(protocol, top['protocol'])
    check(wave, top['wave2'])
    check(folder.parent/'stage0.json', read(protocol)['stage0'])
    if read(protocol)['pins'] != pins() or read(wave)['first'] != sha(protocol):
        raise ValueError('unlocked code')
    locked = read(protocol)['wave1'] + read(wave)['wave2']
    if len(locked) != 16 or {x['name'] for x in locked} != set(top['results']):
        raise ValueError('candidate pool')
    rows, results = [], []
    for c in locked:
        d = folder/c['name']
        check(d/'result.json', top['results'][d.name])
        r = seal_check(d)
        check(d/'peak.pt', r['peak_sha'])
        if r['pins'] != pins() or c != r['config'] or r['unique_pairs'] != [2963, 699]:
            raise ValueError('model provenance')
        hist = read(d/'epochs.json')
        if [v['epoch'] for v in hist] != list(range(c['epochs']+1)):
            raise ValueError('missing epoch')
        if r['initial'] != hist[0] or max(hist[1:], key=priority) != r['best']:
            raise ValueError('epoch choice')
        if max(hist[1:], key=lambda m: m['r2_true']) != r['peak']:
            raise ValueError('reconstruction peak')
        for n, epoch in enumerate(hist[1:], 1):
            step = d/f'steps_{n:02d}.json'
            check(step, r['trace_sha'][n-1])
            s = read(step)
            data = np.asarray(s['data'])
            if (len(data) != r['steps_per_epoch'] or not np.isfinite(data).all() or
                    not np.allclose(data.mean(0), [epoch['train'][k] for k in s['columns']])):
                raise ValueError('step audit')
            if abs(epoch['score']-score(epoch)) > 1.e-12 or eligible(epoch) != epoch['passed']:
                raise ValueError('physics gates')
        rows.append((c, r['best'], hist))
        results.append(r)
    parents = sorted(results[:10], key=lambda r: priority(r['best']), reverse=True)[:2]
    if [Config(**c) for c in locked] != first()+refine([Config(**p['config']) for p in parents]):
        raise ValueError('wave choice')
    if max(results, key=lambda r: priority(r['best']))['config'] != top['scaling_design']:
        raise ValueError('scaling parent')
    chosen = [dict(name=r['config']['name'], key=k, role=role, epoch=r[k]['epoch'],
                   initial=r['initial_sha'], sha256=r[k+'_sha'], score=r[k]['score'])
              for r, k, role in shortlist(results)]
    if chosen != top['entries'] or len(chosen) > 3:
        raise ValueError('unexpected admission')
    return top, rows


def md_table(header, lines):
    def fmt(v):
        return f'{v:.4f}' if isinstance(v, float) else str(v)
    def row(items):
        return '| ' + ' | '.join(map(fmt, items)) + ' |'
    out = [row(header), row(['---']+['---:']*(len(header)-1))]
    for line in lines:
        if len(line) != len(header):
            raise ValueError('table width')
        out.append(row(line))
    return '\n'.join(out)


def ci(values):
    return '[{:.4f}, {:.4f}]'.format(*values)


def doc_tables(top, rows):
    def fields(m, keys):
        return [m[k] for k in keys.split()]
    ids = [(c['name'].split('_')[0], c, m, hist) for c, m, hist in rows]
    tables = []
    epochs = sum(c['epochs'] for c, _, _ in rows)
    tables.append(f'共 {len(rows)} 组，{epochs} 个训练轮次，{epochs*68:,} 个更新步。'
                  '每轮另做完整验证，第 0 轮只作为随机对照。每个结果均回查了加权前的 68 步记录。')
    tables.append(md_table(['模型','选轮/总轮','全量 MRR','其中 12058','其中 2319','真谱 R²',
                            '错配 R²','高 m/z R²','综合分','全过'],
        [(c['name'], f"{m['epoch']}/{c['epochs']}", *fields(m, 'mrr_full mrr_full_12058 mrr_full_2319 '
                         'r2_true r2_mismatch r2_high score'), '是' if eligible(m) else '否')
         for _, c, m, _ in ids]))
    tables.append('### 物理门槛逐项核查\n\n每组按选定轮统计。最后两列另取全程重建最高轮，只用于检查是否漏掉达标轮次。')
    tables.append(md_table(['组','低 m/z','高 m/z','12058','2319','2542','ST002238','真谱 − 错配','95% 区间','最高轮','最高 R²'],
        [(tag, m['r2_low'], m['r2_high'], *m['r2_by_study'], m['r2_gap'], ci(m['r2_gap_ci']),
          p['epoch'], p['r2_true']) for tag, _, m, hist in ids
          for p in [max(hist[1:], key=lambda v: v['r2_true'])]]))
    tables.append('### 检索与几何\n\n重建目标与对比目标完全关闭的支路只作负对照。A4 未训练投影头，A5 和 A6 未训练解码器。'
                  '同人与异人余弦取完整表示，表中差值和区间均乘以 1,000。')
    tables.append(md_table(['组','初始全量','初始头','选轮头','头 12058','头 2319','有效秩','同人/异人','差值 × 1000','95% 区间'],
        [(tag, hist[0]['mrr_full'], hist[0]['mrr_head'], m['mrr_head'], m['mrr_head_12058'],
          m['mrr_head_2319'], m['effective_rank'], f"{m['donor_study_ratio']:.6f}",
          m['donor_gap']*1000, ci([x*1000 for x in m['donor_gap_ci']])) for tag, _, m, hist in ids]))
    tables.append('### 调参与损失\n\n权重依次是重建、真配对、模拟增强和条件流。各目标量纲不同，训练损失只宜组内对照。')
    tables.append(md_table(['组','参数量','权重','τ','初始 γ','选轮 γ 均值¹','首轮损失','末轮损失','末轮全量 MRR','末轮 R²'],
        [(tag, f"{read(BASE/c['name']/'result.json')['parameters']:,}",
          ' / '.join(f'{c[k]:g}' for k in ['mim','pair','aug','flow']), f"{c['tau']:g}", f"{c['gamma']:g}",
          m['gamma'], hist[1]['train']['loss'], hist[-1]['train']['loss'], hist[-1]['mrr_full'],
          hist[-1]['r2_true']) for tag, c, m, hist in ids]))
    tables.append('¹ 取各维度门控参数的绝对值均值。')
    return '\n\n'.join(tables)


if __name__ == '__main__':
    from .v2_figures import matrix, curves
    top, rows = audit()
    matrix(rows)
    curves(rows)
    (PRIVATE/'physical.md').write_text(doc_tables(top, rows)+'\n')
    print('verified', sha(PRIVATE/'top.json'), len(rows), len(top['entries']))
