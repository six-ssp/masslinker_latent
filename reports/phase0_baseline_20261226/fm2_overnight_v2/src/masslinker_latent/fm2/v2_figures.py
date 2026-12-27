"""Render aggregate scientific figures without individual outcomes or spectra."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fonts
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

INK, MUTED, GRID = '#122f49', '#4c657a', '#dce5ed'
TEAL, BLUE, CLAY, VIOLET = '#007766', '#2563a6', '#be4825', '#7150a0'
FIGURES = Path(__file__).resolve().parents[3]/'figures'


def style():
    for weight in ('Regular', 'Bold'):
        file = Path('/usr/share/fonts/opentype/noto') / f'NotoSansCJK-{weight}.ttc'
        if file.is_file():
            fonts.fontManager.addfont(file)
    plt.rcParams.update({'font.family': ['DejaVu Sans', 'Noto Sans CJK JP'],
                         'text.color': INK, 'axes.labelcolor': MUTED, 'axes.titlecolor': INK,
                         'axes.titleweight': 'bold', 'axes.titlesize': 13, 'axes.titlepad': 13,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': GRID,
                         'xtick.color': MUTED, 'ytick.color': INK, 'font.size': 10.5,
                         'axes.unicode_minus': True, 'figure.facecolor': 'white',
                         'grid.color': GRID, 'axes.axisbelow': True, 'grid.linewidth': .8})


def heading(fig, tag, title, info):
    fig.text(.044, .957, 'MASSLINKER  /  FM2     +     '+tag, weight='bold', color=TEAL, fontsize=10)
    fig.text(.044, .904, title, fontsize=21, weight='bold')
    fig.text(.044, .865, info, fontsize=11, color=MUTED)


def save(fig, stem, folder=FIGURES):
    folder.mkdir(exist_ok=True, parents=True)
    fig.savefig(folder/(stem+'.png'), dpi=220, metadata={'Software': 'MassLinker FM2'})
    plt.close(fig)


def matrix(rows, folder=FIGURES):
    style()
    fig, axes = plt.subplots(1, 4, figsize=(14, 9.6), sharey=True)
    heading(fig, '01     PHYSICAL VALIDATION', '未见研究上的检索与重建',
            '每行取该训练组按预定规则选择的一轮 EMA 权重。虚线标出各项门槛。A5、A6 未训练解码器，重建仅作负对照。')
    fig.subplots_adjust(left=.112, right=.982, top=.785, bottom=.128, wspace=.22)
    keys = ['mrr_full', 'mrr_full_2319', 'r2_true', 'r2_high']
    cuts = [.1163, .085, .05, 0.]
    labels = ['全量检索 MRR', 'MTBLS2319 MRR', '居中重建 R²', '高 m/z 区 R²']
    tags = [c['name'].split('_')[0] for c, _, _ in rows]
    for k, (ax, name, cut, label) in enumerate(zip(axes, keys, cuts, labels)):
        ax.set_title(label)
        ax.set_ylim(len(rows)-.5, -.5)
        ax.set_yticks(range(len(rows)), [f'{tag}   ·   {r[1]["epoch"]:02d}' for tag, r in zip(tags, rows)])
        ax.tick_params(axis='y', length=0, pad=10)
        ax.grid(axis='x')
        ax.axvline(cut, color=CLAY, linestyle=(0, (3, 3)), linewidth=1.3)
        ax.axhline(9.5, color=INK, lw=.9)
        for i, (c, m, _) in enumerate(rows):
            if i % 2 == 0:
                ax.axhspan(i-.48, i+.48, color='#f3f7fa', zorder=-1)
            val = m[name]
            other = [m['mrr_head'], None, m['r2_mismatch'], m['r2_high_mismatch']][k]
            if other is not None:
                ax.plot([val, other], [i, i], color='#9db3c3', lw=1.7)
                ax.scatter(other, i, marker='D', s=21, color=VIOLET if k == 0 else MUTED, zorder=2)
            ax.scatter(val, i, s=45, color=TEAL if val > cut else BLUE, zorder=3)
        if k >= 2:
            ax.set_xscale('symlog', linthresh=.03)
            ax.set_xticks([-.5, -.10, 0, .05], ['−.50', '−.10', '0', '.05'])
            ax.tick_params(axis='x', labelsize=9.5)
        else:
            ax.locator_params(axis='x', nbins=4)
        ax.margins(x=.11)
    fig.text(.045, .794, '组  ·  轮', weight='bold')
    fig.text(.044, .056, '圆点为完整表征或真谱，绿色代表超过该列门槛。紫色菱形为 256 维检索头，灰色菱形为同组异人错配。', fontsize=10)
    fig.text(.044, .026, '右两图采用对称对数刻度。m/z ≥ 650 不能确认脂质身份。通过全部门槛还要求四项研究 R² 都为正，且真谱比错配高至少 0.05。', fontsize=10, color=MUTED)
    save(fig, 'physical', folder)


def curves(rows, folder=FIGURES):
    style()
    fig, axes = plt.subplots(4, 4, figsize=(15.8, 12.3))
    heading(fig, '01     TRAINING LOG', '从随机初始化到最后一轮',
            '横轴为 epoch。上栏画检索 MRR，中栏画居中重建 R²（对称对数刻度），下栏画训练损失。竖线为该组选轮。')
    fig.subplots_adjust(left=.07, right=.974, top=.8, bottom=.073, hspace=.96, wspace=.29)
    for ax, (cfg, m, hist) in zip(axes.flat, rows):
        t = np.arange(len(hist))
        key = cfg['name'].split('_')[0]
        ax.set_yscale('symlog', linthresh=.10)
        ax.set_ylim(-1.12, .09)
        ax.set_yticks([-.7, 0], ['−.70', '0'])
        pos = ax.get_position()
        ax.set_position([pos.x0, pos.y0, pos.width, pos.height*.61])
        top = ax.inset_axes([0, 1.09, 1, .55])
        top.set_title(f"{key}    /    {m['epoch']} of {cfg['epochs']}", fontsize=11, pad=5, loc='left')
        top.set_ylim(.073, .165)
        top.set_yticks([.09, .15], ['.09', '.15'])
        top.tick_params(axis='y', length=0, labelsize=9)
        top.axhline(.1163, color='#9cb2c4', lw=.8, ls=':')
        top.axvline(m['epoch'], lw=1, color='#9cb2c4', ls='--')
        top.set_xticks([])
        top.set_xlim(0, len(hist)-1)
        top.plot(t, [row['mrr_full'] for row in hist], c=TEAL, lw=1.65)
        ax.grid(axis='y')
        ax.axvline(m['epoch'], lw=1, color='#9cb2c4', ls='--')
        ax.set_xlim(0, len(hist)-1)
        ax.set_xticks([])
        for k, color, ls in [('r2_true', BLUE, '-'), ('r2_mismatch', CLAY, '--')]:
            ax.plot(t, [row[k] for row in hist], c=color, ls=ls, lw=1.55)
        trend = ax.inset_axes([0, -.60, 1, .50])
        trend.set_facecolor('#f0f4f7')
        trend.plot(t[1:], [v['train']['loss'] for v in hist[1:]], c=MUTED, lw=1.55)
        trend.set_xlim(0, t[-1])
        trend.set_xticks([0, t[-1]//2, t[-1]])
        trend.tick_params(axis='both', length=0, labelsize=8.8)
        trend.set_yticks([])
        trend.text(.98, .81, f"{hist[1]['train']['loss']:.3f} → {hist[-1]['train']['loss']:.3f}",
                   transform=trend.transAxes, ha='right', va='top', fontsize=8.6, color=INK)
    handles = [Line2D([], [], color=c, ls=s, lw=2) for c, s in
               [(TEAL, '-'), (BLUE, '-'), (CLAY, '--'), (MUTED, '-')]]
    fig.legend(handles, ['完整表征 MRR', '真谱 R²', '错配 R²', '训练损失（各组独立刻度）'],
               ncol=4, loc='upper left', bbox_to_anchor=(.039, .854), frameon=False, fontsize=10.5)
    save(fig, 'training', folder)
