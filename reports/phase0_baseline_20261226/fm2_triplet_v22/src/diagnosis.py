"""Report the fixed branch-B contrasts from the sealed aggregate tables only."""
from math import isclose

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2 import v2_figures as f
from .decision import audit, ROOT, SITES, N
from .tables import EXPORT, RECEIPTS

FIGURES = ROOT.parents[1]/'figures'


def attribution(d):
    """AUC differences are linear combinations of within-study contrasts."""
    groups = {}
    for k in ('fm-raw', 'fm-e0', 'hfm-fm'):
        contributions = {}
        for panel, n in zip(SITES, N, strict=True):
            r = d[panel]['10'][k]
            contributions[panel] = [r[metric][0]*n/sum(N) for metric in ('auc', 'acc')]
        for i, metric in enumerate(('auc', 'acc')):
            total = sum(x[i] for x in contributions.values())
            if not isclose(total, d['seven']['10'][k][metric][0], abs_tol=1.e-10):
                raise ValueError('additive identity')
        groups[k] = contributions
    return groups


def interval(ax, i, v, x, digits=4):
    point, lo, hi = v
    color = f.TEAL if lo > 0 else f.CLAY if hi < 0 else f.MUTED
    ax.plot([lo, hi], [i, i], lw=2.4, c=color)
    ax.plot(point, i, 'o', ms=6, color=color)
    ax.text(x, i, f'{point:+.{digits}f}', ha='right', va='center', color=color,
            weight='bold' if lo > 0 or hi < 0 else 'normal', size=10.5)


def layout(ax, title, names, limits, ticks, dividers):
    ax.set_title(title, loc='left')
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.set_ylim(len(names)-.46, -.55)
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(axis='y', length=0, pad=9)
    ax.grid(axis='x')
    ax.axvline(0., color=f.INK, lw=1.05)
    for idx in dividers:
        ax.axhline(idx-.5, color=f.GRID)


def outcomes(d):
    f.style()
    fig, axes = f.plt.subplots(1, 2, figsize=(13.3, 8.5), sharey=True)
    f.heading(fig, '02    FROZEN TRANSFER', 'B6 的预训练增益与原始全谱对照',
              '10 份参照  ·  相同 Ridge 读出  ·  点为 ΔAUC，线为 5,000 次配对重抽的 95% 区间')
    fig.subplots_adjust(left=.167, right=.976, top=.77, bottom=.13, wspace=.075)
    panels = ['seven','macro','six',*SITES,'hz','breast','polar','apolar']
    names = ['七研究加权','七研究等权','去捷克六项','天津肺','温州肺','北京肺','北京胰','捷克胰',
             '肾血清','肾血浆','杭州血浆','乳腺四项加权','西班牙 POLAR','西班牙 APOLAR']
    for ax, key, title in zip(axes, ['fm-e0','fm-raw'], ['B6 减随机初始骨干','B6 减原始全谱'], strict=True):
        vals = [d[p]['10'][key]['auc'] for p in panels]
        axis_min = min(-.35, min(v[1] for v in vals)-.01)
        layout(ax, title, names, (axis_min, .49), [-.30,-.15,0,.15,.30], (3,10))
        for i, v in enumerate(vals):
            if v[2] >= .365:
                raise ValueError('annotation collision')
            interval(ax, i, v, .485)
    fig.text(.044, .043, '绿色区间整体高于 0，橙色整体低于 0，灰色包含 0。两种西班牙提取物为已知参照，分别计分。', color=f.MUTED)
    f.save(fig, 'transfer', FIGURES)


def readouts(tables):
    f.style()
    fig, axes = f.plt.subplots(1, 2, figsize=(13.3, 7.3), sharey=True)
    f.heading(fig, '03    SUPERVISED READOUT', '同一冻结骨干，更换分类头的影响',
              '监督 Triplet 头减 Ridge 的 AUC  ·  同一来源划分与 10 份参照  ·  横线为配对 95% 区间')
    fig.subplots_adjust(left=.18, right=.976, top=.77, bottom=.143, wspace=.08)
    panels = ['seven','six','hz','breast','breast_clean','MSV000097229','breast_day','polar','apolar']
    labels = ['七研究加权','去捷克六项','杭州血浆','乳腺四项加权','乳腺前三项等权','MSV000097229',
              'MSV 同日配对','西班牙 POLAR','西班牙 APOLAR']
    for ax, name in zip(axes, ('B2_from_A9','B6_from_A1'), strict=True):
        layout(ax, name[:2]+'   ·   '+('512' if name[1]=='2' else '384')+' tokens',
               labels, (-.48, .65), [-.4,-.2,0,.2,.4], (2,3,7))
        for i, panel in enumerate(panels):
            value = tables[name][panel]['10']['hfm-fm']['auc']
            if not -.48 < value[1] <= value[2] < .50:
                raise ValueError('interval outside plot')
            interval(ax, i, value, .645)
    fig.text(.044,.052,'正值表示换头后排序改善。乳腺前三项剔除 MSV000097229，同日配对为该研究的 562 个病例与对照组合。', color=f.MUTED)
    f.save(fig, 'readouts', FIGURES)


if __name__ == '__main__':
    tables, passed = audit(EXPORT, RECEIPTS)
    if passed:
        raise ValueError('this report is only for branch B')
    for name, table in tables.items():
        print(name, attribution(table))
    outcomes(tables['B6_from_A1'])
    readouts(tables)
