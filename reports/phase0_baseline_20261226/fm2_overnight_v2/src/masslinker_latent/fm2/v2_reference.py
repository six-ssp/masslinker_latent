"""Reproduce only public ten-reference baselines for an empty admission ledger."""
import matplotlib.pyplot as plt
import numpy as np

from .v2_audit import md_table, read
from .v2_figures import style, heading, save, GRID, BLUE, TEAL, CLAY, MUTED
from .v2_stage0 import ROOT, check

PUBLIC = '2fd7c6c90ad437d6283d978718903a549f9a4cc583f31956179de77b8f38130a'


def archive():
    old = ROOT.parents[2]/'docs/reply-fm2-pretrain-20261227.md'
    check(old, PUBLIC)
    rows = [[v.strip() for v in r.strip('|').split('|')] for r in
            old.read_text().replace('**', '').splitlines() if r.startswith('|')]

    def pair(cell):
        return np.array(list(map(float, cell.replace('%', '').split(' / '))))

    def panel(stem):
        row = next(r for r in rows if r[0].startswith(stem) and len(r) == 7)
        return np.stack([pair(row[i]) for i in [1, 3, 5]])

    others = (693*panel('七研究 693')-255*panel('捷克胰'))/438
    breast = np.mean([np.stack([pair(next(r[-1] for r in rows if
                          r[:2] == [tag, key])) for key in ['原始 0.5 Da', 'FM2', '原始 + gate']])
                      for tag in ['MTBLS8920', 'ST003936', 'ST004098']], axis=0)
    return {
        '七研究加权': panel('七研究 693'), '七研究等权': panel('七研究等权'),
        '去捷克胰六项¹': others, '杭州': panel('杭州血浆'),
        '乳腺四项加权': panel('乳腺 348'), '乳腺四项等权': panel('乳腺等权'),
        '乳腺三项等权¹': breast, '西班牙 POLAR': panel('西班牙 POLAR'),
        '西班牙 APOLAR': panel('西班牙 APOLAR'),
    }


def plot(rows):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(13.7, 8.2), sharey=True)
    fig.subplots_adjust(left=.185, right=.964, top=.743, bottom=.165, wspace=.14)
    heading(fig, '02     HISTORICAL REFERENCE', '四面历史对照，未新增疾病预测',
            '10 份无标签参照  /  仅展示已公开的 1bef034 结果。新模型入围 0 个，未运行本轮四面验收。')
    x = np.asarray(list(rows.values()))
    y = np.arange(len(rows))
    for i, (title, ax) in enumerate(zip(['AUC', '准确率（%）'], axes)):
        ax.grid(axis='x')
        ax.set_title(title, loc='left')
        ax.set_ylim(len(y)-.5, -.5)
        ax.set_yticks(y, list(rows))
        ax.tick_params(axis='y', length=0, pad=10)
        for j in range(0, len(rows), 2):
            ax.axhspan(j-.47, j+.47, color='#f2f6f9', zorder=-1)
        for j, (color, mark, name) in enumerate([(MUTED, 's', '原始全谱'),
                (TEAL, 'o', '首轮冻结 FM2'), (BLUE, 'D', '原始全谱 + gate')]):
            ax.scatter(x[:, j, i], y+(j-1)*.19, c=color, s=42, marker=mark, label=name)
        ax.axhline(3.5, color=GRID)
        ax.axhline(6.5, color=GRID)
        ax.axvline([.5, 50][i], color=CLAY, lw=1, ls=':')
        ax.margins(x=.09)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3,
               loc='upper right', bbox_to_anchor=(.97,.835), fontsize=10.8)
    fig.text(.045, .069, '¹ 用公开表中四舍五入后的数值复算。乳腺三项排除 MSV000097229，乳腺的 gate 在三个来源内重拟合。', color=MUTED)
    fig.text(.045, .031, '西班牙两种提取物已在 M5 拆封，可能来自同一批人，分别列示。', color=MUTED)
    save(fig, 'transfer')


if __name__ == '__main__':
    decision = read(ROOT/'private/decision.json')
    if decision['reason'] != 'no_admission' or decision['evaluated']:
        raise RuntimeError('only valid for an empty admission ledger')
    check(ROOT/'private/top.json', decision['top'])
    rows = archive()
    plot(rows)
    print(md_table(['评测面', '原始全谱', '旧冻结 FM2', '旧全谱 + gate', '本轮'],
                   [(label, *(f'{a:.4f} / {b:.2f}%' for a, b in values), '未运行')
                    for label, values in rows.items()]))
