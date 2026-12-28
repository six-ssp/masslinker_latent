"""Check the complete label-free shortlist before opening an evaluation workspace."""
import json
from pathlib import Path

from . import train as t


def load(path):
    return json.loads(path.read_text())


def audit(expected):
    p = t.PRIVATE/'frozen.json'
    t.check(p, expected)
    receipt = load(p)
    for name in ('protocol', 'followup'):
        t.check(t.BASE/(name+'.json'), receipt[name])
    if load(t.BASE/'protocol.json')['pins'] != t.pins():
        raise ValueError('unlabelled training code changed')
    if len(receipt['results']) != 5:
        raise ValueError('need all five runs')
    rows, counts = [], {}
    for name, digest in sorted(receipt['results'].items()):
        folder = t.BASE/name
        t.check(folder/'result.json', digest)
        r = t.seal_check(folder)
        epochs = load(folder/'epochs.json')
        if [m['epoch'] for m in epochs] != list(range(41)):
            raise ValueError('incomplete training')
        if max(epochs[1:], key=t.priority) != r['best'] or epochs[0] != r['initial']:
            raise ValueError('invalid checkpoint')
        def above(m):
            return m['mrr_full'] > .135 and m['mrr_head'] > .125 and m['mrr_full_2319'] >= .110
        counts[name] = (sum(map(above, epochs[1:])), sum(map(t.eligible, epochs[1:])),
                        max((m['effective_rank'] for m in epochs[1:] if above(m)), default=None))
        rows.append(r)
    winner = max(rows[:3], key=lambda r: t.priority(r['best']))
    if receipt['flow_source'] != t.entry(winner):
        raise ValueError('wrong flow input')
    t.check(Path(__file__).with_name('transport.py'), receipt['flow_code'])
    for name, digest in receipt['flow'].items():
        t.check(t.BASE/'T6_pos_latent_flow'/name, digest)
    old = t.archived()
    if receipt['entries'] != old+[t.entry(r) for r in t.shortlist(rows)]:
        raise ValueError('frozen roster mismatch')
    return receipt, rows, counts


def chart(rows, old):
    from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2 import v2_figures as f
    f.style()
    fig, axes = f.plt.subplots(1, 3, figsize=(13, 7.4), sharey=True)
    f.heading(fig, '01    POSITIONAL RETRIEVAL', '保留通路与频带位置后的跨极性检索',
              '309 对同标本  ·  圆点为选定轮，空心点为随机初始，虚线为本轮准入线。前两行仅作历史参照。')
    fig.subplots_adjust(left=.184, right=.976, bottom=.14, top=.767, wspace=.24)
    labels = ['B2   历史池化', 'B6   历史池化', 'T1   Hinge', 'T2   Softplus',
              'T3   Softplus + MIM', 'T4   紧投影', 'T5   InfoNCE']
    series = [load(t.OLD/'stage1'/r['name']/'result.json') for r in old]+rows
    for j, (key, cut, title) in enumerate([('mrr_full', .135, '完整表示 MRR'),
                                          ('mrr_head', .125, '投影 MRR'),
                                          ('effective_rank', 8, '有效秩')]):
        ax = axes[j]
        upper = max(cut, *(r[x][key] for r in series for x in ('initial','best')))
        ax.set_xlim(0, upper*1.29)
        ax.set_ylim(6.6, -.55)
        ax.set_title(title)
        ax.grid(axis='x')
        ax.axvline(cut, linestyle='--', color=f.CLAY, lw=1.25)
        ax.axhline(1.5, color=f.GRID)
        ax.set_yticks(range(7), labels)
        ax.tick_params(axis='y', length=0, pad=11)
        for i, r in enumerate(series):
            a, b = r['initial'][key], r['best'][key]
            color = f.MUTED if i < 2 else f.BLUE if i == 6 else f.TEAL
            ax.plot([a,b], [i,i], color=color, lw=1.65)
            ax.plot(a,i,'o', mec=color, mfc='white', ms=6)
            ax.plot(b,i,'o', color=color, ms=7)
            ax.text(max(a,b)+upper*.04, i, f'{b:.2f}' if j==2 else f'{b:.4f}',
                    color=color, va='center', size=10, bbox=dict(facecolor='white', edgecolor='none', pad=.3))
    fig.text(.044,.04,'B2、B6 由执行单单列验收。新模型还须满足 MTBLS2319 完整表示 MRR ≥ 0.110。', color=f.MUTED)
    f.save(fig, 'triplet', t.ROOT/'figures')


if __name__ == '__main__':
    import sys
    manifest, models, counts = audit(sys.argv[1])
    print(counts)
    chart(models, manifest['entries'][:2])
