"""M6b aggregate figures. No samples, source text, or individual outputs."""
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

PRIVATE = Path(__file__).resolve().parents[1]/'private'
FONT = [font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+k+'.ttc')
        for k in ('Regular', 'Bold')]
INK, GRAY, LIGHT, SHADE = '#142e44', '#496378', '#d2dde6', '#edf3f7'
BLUE, TEAL, CLAY, SOFT = '#225bb4', '#007b6e', '#b0462f', '#e1f4ee'
fig = None


def read(name):
    return json.loads((PRIVATE/name).read_bytes())


def word(x, y, value, size=11, color=INK, bold=False, align='left'):
    fig.text(x, y, value, color=color, fontsize=size, va='center', ha=align,
             fontproperties=FONT[int(bold)])


def rect(x, y, w, h, color):
    fig.add_artist(Rectangle((x, y), w, h, facecolor=color, edgecolor='none',
                             transform=fig.transFigure, zorder=-2))


def line(x1, y1, x2, y2, color=LIGHT, lw=.9, style='-'):
    fig.add_artist(Line2D([x1, x2], [y1, y2], lw=lw, color=color, linestyle=style,
                          transform=fig.transFigure, zorder=-1))


def dot(x, y, color, size=6):
    fig.add_artist(Line2D([x], [y], color=color, marker='o', markersize=size,
                          transform=fig.transFigure))


def start(n, title, subtitle):
    global fig
    fig = plt.figure(figsize=(14, 8.5), facecolor='white')
    rect(0, .988, 1, .012, TEAL)
    word(.04, .944, 'MASSLINKER     /     M6b     +     QWEN3-8B', 11, TEAL, True)
    word(.96, .944, f'2026.12.28      /      {n:02d}', 11, GRAY, True, 'right')
    word(.04, .876, title, 22, INK, True)
    word(.04, .818, subtitle, 11.4, GRAY)
    line(.04, .782, .96, .782)


def finish(name, note):
    line(.04, .085, .96, .085)
    word(.04, .047, note, 10, GRAY)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in fig.texts]
    for i, b in enumerate(boxes):
        if not all(fig.bbox.contains(*v) for v in (b.p0, b.p1)):
            raise ValueError('text outside canvas')
        for j in range(i):
            if b.overlaps(boxes[j]):
                raise ValueError((fig.texts[i].get_text(), fig.texts[j].get_text()))
    fig.savefig(PRIVATE/(name+'.png'), dpi=300)
    fig.savefig(PRIVATE/(name+'_view.png'), dpi=95)
    plt.close(fig)


def a2():
    a = read('aprobe.json')['panels']
    r = read('folds/rank.json')['arms']
    start(1, '从 512 个代谢 token 到一个分类词，排序能力在哪里变化？',
          '上图为五个开发研究的样本量加权结果。下表按同一来源折和同一组十份无标签参照比较。')
    word(.04, .742, 'A    分层 AUC   /   下排为超出随机水平的相对比例', 13, INK, True)
    word(.54, .742, 'B    逐通路遮挡 Top-3 命中率', 13, INK, True)
    d = a['dev']
    stages = ['input', 'slots', 'projected', 'hidden', 'a2']
    axis = [.085, .185, .285, .385, .485]
    for v in (.4, .5, .6, .7, .8):
        y = .48+(v-.4)*.44
        word(.055, y, f'{v:.1f}', 9, GRAY, False, 'center')
        line(.075, y, .50, y, GRAY if v == .5 else LIGHT, .8, '--' if v == .5 else '-')
    for j, (k, name, x) in enumerate(zip(stages, ('T2', '8 槽', 'MLP 后', '末层', '分类词'), axis)):
        v = d[k]['real']['auc'][0]
        y = .48+(v-.4)*.44
        col = CLAY if k == 'a2' else TEAL
        if j:
            line(axis[j-1], prev, x, y, col, 2)
        prev = y
        dot(x, y, col, 7)
        word(x, y+.031, f'{v:.3f}', 10, col, True, 'center')
        word(x, .447, name, 10, GRAY, False, 'center')
        word(x, .418, f"{100*d['retention'][k]:.1f}%", 9.4, col, True, 'center')
    line(.52, .42, .52, .747)
    for i, (key, name, col) in enumerate(zip(('real', 'swap', 'freq'),
                                             ('真实谱', '同研究换谱', '高频猜测'), (TEAL, CLAY, GRAY))):
        x, y = .638, .661-.078*i
        v, lo, hi = r['dev'][key]
        word(.54, y, name, 11, col, True)
        rect(x, y-.012, .20, .024, SHADE)
        rect(x, y-.012, v, .024, col)
        word(.820, y, f'{100*v:.2f}%', 12, col, True)
        word(.96, y, f'[{100*lo:.1f}, {100*hi:.1f}]', 9.5, GRAY, False, 'right')
    word(.54, .439, '每例预测三条，统计与遮挡教师前三条的重合比例。', 10.2, GRAY)
    line(.04, .397, .96, .397)
    cols = [.215, .33, .445, .56, .685, .86]
    for x, label in zip([.042]+cols, ['AUC', '真实 K/V', '清零', '换谱', '第 0 轮', '同折 Ridge', '真实减换谱 95% 区间']):
        word(x, .362, label, 10.5, GRAY, True, 'left' if x < .1 else 'center')
    for i, (k, name) in enumerate([('lung', '三肺加权'), ('pan', '两胰加权'), ('dev', '五研究加权'),
                                   ('hz', '杭州'), ('es', '西班牙 POLAR')]):
        y = .32-.046*i
        row = a[k]['a2']
        if i == 2:
            rect(.04, y-.021, .92, .042, SOFT)
        word(.045, y, name, 10.5, INK, i == 2)
        for j, key in enumerate(['real', 'zero', 'swap', 'epoch0', 'ridge']):
            v = a[k]['ridge'][0] if key == 'ridge' else row[key]['auc'][0]
            word(cols[j], y, f'{v:.4f}', 11, TEAL if j == 0 else INK, j == 0, 'center')
        _, lo, hi = row['real-swap']['auc']
        word(cols[-1], y, f'[{lo:+.4f}, {hi:+.4f}]', 10.6, GRAY, False, 'center')
    finish('fig1_alignment', '前四点为相同的线性探针，最后一点为 Qwen 分类词对数概率差。区间使用 5,000 次配对重抽。西班牙已拆封。')

def b2():
    report = read('b_audit.json')
    d = report['all']
    start(2, '保留卡片、交换谱或隐藏分数，模型能否发现冲突？',
          '杭州 101 份与已拆封西班牙 80 份。两组独立拟合，共用 725 条训练样本、词元目标、顺序和 LoRA 超参。')
    word(.04, .735, 'A    六臂审计', 13, INK, True)
    word(.77, .735, '连续前缀 + 卡片', 11, TEAL, True, 'right')
    word(.955, .735, '纯文本对照', 11, BLUE, True, 'right')
    for i, (arm, name, indicator, key) in enumerate([
            ('B1', '真谱真卡', '误报冲突', 'conflict'), ('B2', '清零前缀', '提示缺失', 'missing'),
            ('B3', '仅换谱', '标记冲突且暂缓', 'conflict_defer'), ('B4', '仅换卡', '标记冲突且暂缓', 'conflict_defer'),
            ('B5', '全空', '明确弃权', 'abstain'), ('B6', '遮值', '还原卡片方向', 'direction')]):
        y = .676 - .056*i
        if i % 2 == 0:
            rect(.04, y-.027, .92, .054, SHADE)
        word(.05, y, arm, 11, GRAY, True)
        word(.102, y, name, 11, INK, True)
        word(.232, y, indicator, 10.5)
        for j, (k, color) in enumerate([('kv', TEAL), ('text', BLUE)]):
            row = d[k][arm]
            n, num = row['n'], row[key]
            y0 = y+.009-.018*j
            line(.418, y0, .615, y0, LIGHT, 4)
            if num:
                line(.418, y0, .418+.197*num/n, y0, color, 4)
            word(.77+.185*j, y, f'{num} / {n}     {100*num/n:.1f}%', 11, color, True, 'right')
    line(.04, .35, .96, .35)
    for j, (key, title) in enumerate([
            ('kv_B3_opposite_conflict', 'B    异向换谱冲突率减真卡误报率'),
            ('B6_direction', 'C    遮值方向恢复率减纯文本对照')]):
        col = TEAL if j == 0 else BLUE
        x = .04 + j*.48
        c = d['pairs'][key]
        word(x, .303, title, 12, INK, True)
        word(x, .219, f"{100*c['delta']:+.2f} 个百分点", 18, col, True)
        word(x+.432, .219, f"n = {c['n']}    p = {c['p']:.4g}", 11, GRAY, True, 'right')
        lo, hi = c['ci95']
        word(x, .139, f"配对 95% 区间  [{100*lo:+.2f}, {100*hi:+.2f}]      新增 {c['wins']}    失去 {c['losses']}", 10.4, GRAY)
    finish('fig2_conflict', 'B1 和 B3 的文字完全相同。异向按两卡的联合边界符号定义。B6 的主指标为卡片方向恢复，疾病结局另列。')


def overview():
    a = read('aprobe.json')['panels']
    b = read('b_audit.json')['all']
    start(3, '从原窗分类到连续前缀，分别验证排序、解释与冲突提示',
          '三项问题使用不同的评测设计。左栏为历史七研究，中央和右栏为本轮重新冻结的验证结果。')
    for j, (label, title, sub) in enumerate([
            ('01    定量表示', '七研究整院留出', '693 份   /   历史加权 AUC'),
            ('02    语言读出', '同折输入对照', '526 份   /   三肺两胰加权 AUC'),
            ('03    证据核对', '卡片与谱的互补性', '181 份   /   杭州与已知西班牙')]):
        x, col = .04+j*.315, (GRAY, TEAL, BLUE)[j]
        rect(x, .227, .29, .505, SHADE)
        rect(x, .726, .29, .006, col)
        word(x+.015, .677, label, 11, col, True)
        word(x+.015, .602, title, 15, INK, True)
        word(x+.015, .55, sub, 10, GRAY)
        line(x+.015, .516, x+.275, .516)
        rows = [
            [('1.0 原窗 ML · 单谱', '0.5509'), ('1.0 通路 gate · 单谱', '0.6737'),
             ('2.0 T2 · 十参照', '0.7197'), ('2.0 T2 + 原谱 · 十参照', '0.6729')],
            [('T2 同折 Ridge', f"{a['dev']['ridge'][0]:.4f}"),
             ('8 槽探针', f"{a['dev']['slots']['real']['auc'][0]:.4f}"),
             ('Qwen 末层探针', f"{a['dev']['hidden']['real']['auc'][0]:.4f}"),
             ('Qwen 分类词', f"{a['dev']['a2']['real']['auc'][0]:.4f}")],
            [('真卡原始误放', f"{b['kv']['B1']['false_release']}/181"),
             ('异向换谱检出', f"{b['kv']['B3']['opposite_conflict']}/{b['kv']['B3']['opposite']}"),
             ('遮值还原 · 有谱', f"{b['kv']['B6']['direction']}/181"),
             ('遮值还原 · 纯文本', f"{b['text']['B6']['direction']}/181")]][j]
        for i, (metric, value) in enumerate(rows):
            y = .47-.064*i
            word(x+.015, y, metric, 10.5)
            word(x+.275, y, value, 12.3, col, True, 'right')
    word(.042, .154, '判读边界', 12, INK, True)
    word(.152, .154, '历史结果的参照预算不同。语言读出按同一首组参照重算。证据核对衡量模型是否利用谱与文本的一致性。', 11, GRAY)
    finish('fig3_overview', '历史数值来自冻结补测与阶段汇报。B6 仅衡量能否恢复遮住的联合方向。所有结果限于研究用途。')


if __name__ == '__main__':
    a2()
    b2()
    overview()
